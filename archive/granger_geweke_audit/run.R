# Run from the repository root: LC_ALL=C Rscript --vanilla granger_geweke_audit/run.R [workers] [nboots]
args <- commandArgs(trailingOnly = TRUE)
workers <- if (length(args)) as.integer(args[1]) else 8L
nboots <- if (length(args) >= 2L) as.integer(args[2]) else 199L
stopifnot(!is.na(workers), workers >= 1L, !is.na(nboots), nboots >= 2L)

out <- "granger_geweke_audit"
dataset_dir <- "vlgranger_test_data"
max_lag <- 25L
alpha <- 0.05
seed_base <- 20261207L
RNGkind("Mersenne-Twister", "Inversion", "Rejection")
files <- sort(list.files(dataset_dir, pattern = "\\.mat$", full.names = TRUE), method = "radix")
metadata_path <- file.path(dataset_dir, "dataset_metadata.json")
manifest <- jsonlite::fromJSON(metadata_path)
prefix <- c(basic = "basic_causation", broadband = "broadband", multifreq = "multifreq",
            random = "random_noise", variable = "variable_lag")
expected_names <- sprintf("%s_%03d.mat", prefix[manifest$type], manifest$dataset_num)
stopifnot(length(files) == 240L, !anyDuplicated(expected_names),
          setequal(basename(files), expected_names))
manifest <- manifest[match(basename(files), expected_names), ]
stopifnot(sum(manifest$true_causality) == 120L)

invisible(loadNamespace("grangers"))
invisible(loadNamespace("R.matlab"))
dependencies <- c("grangers", "R.matlab", "vars", "tseries", "jsonlite",
                  "VLTimeCausality", "RTransferEntropy")
versions <- vapply(dependencies, function(pkg) {
  if (requireNamespace(pkg, quietly = TRUE)) packageDescription(pkg, fields = "Version") else NA_character_
}, character(1))
config <- list(
  started_at = format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z", tz = "Asia/Bangkok"),
  r_version = R.version.string, platform = R.version$platform, dependencies = as.list(versions),
  dataset_dir = dataset_dir, dataset_count = length(files), manifest = metadata_path,
  input_order = "sorted by filename (radix)", positive_class = "X causes Y",
  original_script = "simulated_dataset.r", generator = "bandpass-granger.ipynb cell index 9",
  max_lag = max_lag, ic = "SC", type_chosen = "const", p = 0L,
  original_prediction = "sum of X->Y spectrum > sum of Y->X spectrum, na.rm=TRUE",
  inference = "grangers::Granger.inference.unconditional", nboots = nboots,
  bp = NULL, ts_boot = 1L, alpha = alpha, conf = 1 - alpha,
  bootstrap_prediction = "any native freq_max_x.to.y (package Bonferroni option)",
  pointwise_prediction = "any native freq_x.to.y (unadjusted alternative)",
  frequency_units = "cycles per sample", seed_base = seed_base, rng = RNGkind(),
  seed_rule = "seed_base + one-based sorted file index", workers = workers,
  missing_prediction = "NA on package error or no usable inference; use available and paired scopes",
  f1_convention = "both fixed labels for macro F1; zero score for a zero F1 denominator",
  fpr_convention = "NA if no actual negatives"
)
jsonlite::write_json(config, file.path(out, "config.json"), auto_unbox = TRUE, pretty = TRUE, null = "null")
paths <- c("bandpass-granger.ipynb", "simulated_dataset.r", "matfileTest.r", "csvfiletest.r",
           "waveletGranger.r", metadata_path, files)
write.csv(data.frame(path = paths, md5 = unname(tools::md5sum(paths))),
          file.path(out, "input_md5.csv"), row.names = FALSE)

log_progress <- function(...) {
  cat(sprintf("[%s] %s\n", format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z", tz = "Asia/Bangkok"),
              sprintf(...)))
  flush.console()
}

capture_call <- function(method, filename, run) {
  warnings <- character()
  error <- NA_character_
  elapsed <- system.time({
    value <- tryCatch(withCallingHandlers(run(), warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) {
      error <<- conditionMessage(e)
      NULL
    })
  })[["elapsed"]]
  warning_counts <- table(warnings)
  warning_text <- paste(sprintf("%s [%d]", names(warning_counts), as.integer(warning_counts)),
                        collapse = " | ")
  log_progress("%s %s elapsed=%.3fs warnings=%d %s", method, filename, elapsed,
               length(warnings), if (is.na(error)) "ok" else paste("error:", error))
  if (length(warnings)) log_progress("%s %s warning detail: %s", method, filename, warning_text)
  list(value = value, error = error, warning_count = length(warnings),
       warnings = warning_text, elapsed = elapsed)
}

data <- lapply(seq_along(files), function(i) {
  mat <- R.matlab::readMat(files[i])
  x <- as.vector(mat$x)
  y <- as.vector(mat$y)
  type <- as.character(mat$metadata["type", 1, 1])
  actual <- as.logical(mat$metadata["true.causality", 1, 1])
  stopifnot(identical(type, manifest$type[i]), identical(actual, manifest$true_causality[i]),
            length(x) == manifest$length[i], length(x) == length(y), length(x) >= 50L,
            all(is.finite(x)), all(is.finite(y)))
  list(filename = basename(files[i]), x = x, y = y)
})

parallel_map <- function(run) {
  results <- parallel::mclapply(seq_along(data), run, mc.cores = workers, mc.set.seed = FALSE)
  stopifnot(all(vapply(results, is.data.frame, logical(1))))
  do.call(rbind, results)
}

log_progress("Starting original direction comparison on %d verified MAT files", length(data))
original <- parallel_map(function(i) {
  d <- data[[i]]
  result <- capture_call("original", d$filename, function() {
    fit <- grangers::Granger.unconditional(x = d$x, y = d$y, plot = FALSE,
                                          max.lag = max_lag, type.chosen = "const")
    xy <- sum(fit$Unconditional_causality_x.to.y, na.rm = TRUE)
    yx <- sum(fit$Unconditional_causality_y.to.x, na.rm = TRUE)
    list(xy = xy, yx = yx, predicted = !is.na(xy) && !is.na(yx) && xy > yx)
  })
  data.frame(filename = d$filename, regime = manifest$type[i], n = length(d$x),
             actual = manifest$true_causality[i],
             original_predicted = if (is.null(result$value)) NA else result$value$predicted,
             original_sum_x_to_y = if (is.null(result$value)) NA_real_ else result$value$xy,
             original_sum_y_to_x = if (is.null(result$value)) NA_real_ else result$value$yx,
             original_error = result$error, original_warning_count = result$warning_count,
             original_warnings = result$warnings, original_elapsed_s = result$elapsed)
})
write.csv(original, file.path(out, "original_predictions.csv"), row.names = FALSE)

format_frequencies <- function(x) paste(format(x, digits = 16, trim = TRUE), collapse = ";")
log_progress("Starting native bootstrap on %d MAT files (%d resamples each)", length(data), nboots)
bootstrap <- parallel_map(function(i) {
  d <- data[[i]]
  seed <- seed_base + i
  set.seed(seed)
  result <- capture_call("bootstrap", d$filename, function() {
    fit <- grangers::Granger.inference.unconditional(
      x = d$x, y = d$y, ic.chosen = "SC", max.lag = max_lag, plot = FALSE,
      type.chosen = "const", p = 0, nboots = nboots, conf = 1 - alpha, bp = NULL, ts_boot = 1
    )
    if (!is.list(fit)) stop(as.character(fit))
    if (!isTRUE(fit$stat_yes == 1)) stop("No stationary bootstrap fits returned")
    required <- c("freq_x.to.y", "freq_y.to.x", "freq_max_x.to.y", "freq_max_y.to.x",
                  "quantile_unconditional_causality_x.to.y", "quantile_unconditional_causality_y.to.x",
                  "q_max_x", "q_max_y", "non_stationarity_rate", "delay_mean")
    stopifnot(all(required %in% names(fit)),
              all(is.finite(unlist(fit[required], use.names = FALSE))),
              fit$nboots == nboots, fit$n == length(d$x), fit$confidence_level == 1 - alpha)
    fit
  })
  fit <- result$value
  scalar <- function(name) if (is.null(fit)) NA_real_ else unname(fit[[name]])
  freq <- function(name) if (is.null(fit)) NA_character_ else format_frequencies(fit[[name]])
  has_frequency <- function(name) if (is.null(fit)) NA else length(fit[[name]]) > 0L
  data.frame(filename = d$filename, bootstrap_seed = seed,
             bootstrap_predicted = has_frequency("freq_max_x.to.y"),
             bootstrap_reverse = has_frequency("freq_max_y.to.x"),
             bootstrap_pointwise_predicted = has_frequency("freq_x.to.y"),
             bootstrap_pointwise_reverse = has_frequency("freq_y.to.x"),
             bonferroni_freq_x_to_y = freq("freq_max_x.to.y"),
             bonferroni_freq_y_to_x = freq("freq_max_y.to.x"),
             pointwise_freq_x_to_y = freq("freq_x.to.y"), pointwise_freq_y_to_x = freq("freq_y.to.x"),
             bonferroni_cutoff_x_to_y = scalar("q_max_y"), bonferroni_cutoff_y_to_x = scalar("q_max_x"),
             pointwise_cutoff_x_to_y = scalar("quantile_unconditional_causality_x.to.y"),
             pointwise_cutoff_y_to_x = scalar("quantile_unconditional_causality_y.to.x"),
             nonstationary_rate = scalar("non_stationarity_rate"), mean_bootstrap_lag = scalar("delay_mean"),
             bootstrap_error = result$error, bootstrap_warning_count = result$warning_count,
             bootstrap_warnings = result$warnings, bootstrap_elapsed_s = result$elapsed)
})
stopifnot(identical(original$filename, bootstrap$filename))
predictions <- cbind(original, bootstrap[, names(bootstrap) != "filename"])
write.csv(predictions, file.path(out, "predictions.csv"), row.names = FALSE)

score <- function(actual, predicted) {
  present <- !is.na(predicted)
  y <- actual[present]
  p <- predicted[present]
  tp <- sum(y & p)
  fp <- sum(!y & p)
  tn <- sum(!y & !p)
  fn <- sum(y & !p)
  class_f1 <- function(hits) {
    denominator <- 2 * hits + fp + fn
    if (denominator == 0) 0 else 2 * hits / denominator
  }
  n <- length(y)
  data.frame(n_total = length(actual), n_scored = n, n_missing = sum(!present),
             tp = tp, fp = fp, tn = tn, fn = fn,
             accuracy = if (n) (tp + tn) / n else NA_real_,
             binary_f1 = if (n) class_f1(tp) else NA_real_,
             macro_f1 = if (n) mean(c(class_f1(tp), class_f1(tn))) else NA_real_,
             false_positive_rate = if (fp + tn) fp / (fp + tn) else NA_real_)
}
methods <- c(original = "original_predicted", bootstrap = "bootstrap_predicted",
             bootstrap_pointwise = "bootstrap_pointwise_predicted")
groups <- c(list(overall = seq_len(nrow(predictions))), split(seq_len(nrow(predictions)), predictions$regime))
paired <- complete.cases(predictions[, unname(methods)])
metrics <- do.call(rbind, lapply(c("available", "paired"), function(scope) {
  do.call(rbind, lapply(names(groups), function(regime) {
    rows <- groups[[regime]]
    do.call(rbind, lapply(names(methods), function(method) {
      values <- predictions[[methods[[method]]]][rows]
      if (scope == "paired") values[!paired[rows]] <- NA
      cbind(data.frame(scope = scope, regime = regime, method = method),
            score(predictions$actual[rows], values))
    }))
  }))
}))
write.csv(metrics, file.path(out, "metrics.csv"), row.names = FALSE)
print(metrics, row.names = FALSE)
log_progress("Finished. Original errors: %d. Bootstrap errors: %d. Paired predictions: %d/%d.",
             sum(!is.na(original$original_error)), sum(!is.na(bootstrap$bootstrap_error)),
             sum(paired), nrow(predictions))
