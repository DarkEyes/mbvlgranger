# Run from the repository root: LC_ALL=C Rscript --vanilla granger_geweke_bc_audit/run.R
out <- "granger_geweke_bc_audit"
previous <- "granger_geweke_audit"
dataset_dir <- "vlgranger_test_data"
frequency <- (1:49) / 100
alpha <- 0.05
max_lag <- 25L
stamp <- function() format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z", tz = "Asia/Bangkok")
dependencies <- c("grangers", "vars", "R.matlab", "jsonlite")
config <- list(
  started_at = stamp(), r_version = R.version.string, platform = R.version$platform,
  dependencies = as.list(setNames(vapply(dependencies, function(pkg) {
    packageDescription(pkg, fields = "Version")
  }, character(1)), dependencies)),
  dataset_dir = dataset_dir, prior_audit = previous, expected_dataset_count = 240L,
  estimator = "grangers::Granger.unconditional", ic_chosen = "SC", max_lag = max_lag,
  type_chosen = "const", p = 0L, target = "X -> Y", alpha = alpha,
  frequency_cycles_per_sample = frequency, endpoints = "DC and Nyquist excluded",
  inference = "Breitung-Candelon linear restrictions, OLS Wald F in the full Y equation",
  denominator_df = "(n-p)-(2p+1)=n-3p-1 for full-rank bivariate VAR(p) with intercept",
  numerator_df = "rank of restriction matrix; 1 for VAR(1), 2 otherwise on the interior grid",
  correction = "Bonferroni across distinct frequency hypotheses within each dataset",
  duplicate_restrictions = "All interior frequencies test the same null for VAR(1) and VAR(2); count once",
  decision = "any adjusted p-value <= alpha",
  coverage = "Missing prediction on estimator or inference error; compare paired scores on common cases",
  macro_f1 = "mean of both fixed-label F1 scores, zero for a zero class F1 denominator",
  fpr = "undefined if no actual negatives"
)
jsonlite::write_json(config, file.path(out, "config.json"), auto_unbox = TRUE, pretty = TRUE)

prior <- read.csv(file.path(previous, "predictions.csv"))
prior_metrics <- read.csv(file.path(previous, "metrics.csv"))
files <- sort(list.files(dataset_dir, pattern = "\\.mat$", full.names = TRUE), method = "radix")
hashes <- read.csv(file.path(previous, "input_md5.csv"))
paths <- c(file.path(dataset_dir, "dataset_metadata.json"), files)
expected_hashes <- hashes$md5[match(paths, hashes$path)]
stopifnot(nrow(prior) == 240L, !anyDuplicated(prior$filename),
          identical(basename(files), prior$filename),
          identical(unname(tools::md5sum(paths)), expected_hashes))
provenance_paths <- c(paths, file.path(previous, c("predictions.csv", "metrics.csv", "input_md5.csv")))
provenance <- data.frame(path = provenance_paths, md5 = unname(tools::md5sum(provenance_paths)))
write.csv(provenance, file.path(out, "input_md5.csv"), row.names = FALSE)
cat(stamp(), "Verified 240 MAT hashes and the metadata manifest against the prior audit.\n")
invisible(loadNamespace("grangers"))

# Each row basis has the same null space as the BC cosine/sine restrictions.
restriction_basis <- function(p, f) {
  if (p <= 2L) return(diag(p))
  angle <- 2 * pi * f * seq_len(p)
  decomp <- qr(cbind(cos(angle), sin(angle)))
  stopifnot(decomp$rank == 2L)
  t(qr.Q(decomp))
}

test_equation <- function(equation, p) {
  causes <- paste0("x.l", seq_len(p))
  coefficients <- coef(equation)
  stopifnot(equation$rank == length(coefficients), all(is.finite(coefficients)),
            all(causes %in% names(coefficients)), df.residual(equation) > 0L)
  covariance <- vcov(equation)[causes, causes, drop = FALSE]
  df_resid <- df.residual(equation)
  # The same hypothesis is repeated at all interior frequencies when p <= 2.
  indices <- if (p <= 2L) 1L else seq_along(frequency)
  points <- lapply(indices, function(i) {
    R <- restriction_basis(p, frequency[i])
    rank <- nrow(R)
    difference <- drop(R %*% coefficients[causes])
    dispersion <- R %*% covariance %*% t(R)
    statistic <- sum(forwardsolve(t(chol(dispersion)), difference)^2) / rank
    raw_p <- pf(statistic, rank, df_resid, lower.tail = FALSE)

    # Independently verify against the restricted-versus-unrestricted RSS F test.
    frame <- model.frame(equation)
    # vars adds an intercept flag after fitting an explicit constant column.
    design <- as.matrix(frame[names(coefficients)])
    cause_cols <- match(causes, colnames(design))
    nuisance <- design[, -cause_cols, drop = FALSE]
    if (rank < p) {
      null_basis <- qr.Q(qr(t(R)), complete = TRUE)[, (rank + 1L):p, drop = FALSE]
      nuisance <- cbind(nuisance, design[, cause_cols, drop = FALSE] %*% null_basis)
    }
    response <- model.response(frame)
    rss_full <- sum(residuals(equation)^2)
    restricted <- lm.fit(nuisance, response)
    stopifnot(restricted$rank == ncol(nuisance))
    rss_reduced <- sum(restricted$residuals^2)
    rss_f <- (rss_reduced - rss_full) * df_resid / (rank * rss_full)
    stopifnot(is.finite(statistic), is.finite(raw_p),
              abs(statistic - rss_f) < 1e-7 * max(1, statistic))
    data.frame(df_numerator = rank, df_denominator = df_resid, f_stat = statistic,
               p_raw = raw_p, abs_f_difference = abs(statistic - rss_f))
  })
  points <- do.call(rbind, points)
  points$p_adjusted <- p.adjust(points$p_raw, method = "bonferroni")
  if (p <= 2L) points <- points[rep(1L, length(frequency)), , drop = FALSE]
  points$frequency_cycles_per_sample <- frequency
  points$reject <- points$p_adjusted <= alpha
  points
}

evaluate <- function(i) {
  file <- files[i]
  filename <- basename(file)
  mat <- R.matlab::readMat(file)
  x <- as.vector(mat$x)
  y <- as.vector(mat$y)
  stopifnot(length(x) == prior$n[i], length(y) == prior$n[i],
            identical(as.character(mat$metadata["type", 1, 1]), prior$regime[i]),
            identical(as.logical(mat$metadata["true.causality", 1, 1]), prior$actual[i]))
  p <- NA_integer_
  stage <- "VAR"
  error <- NA_character_
  warnings <- character()
  result <- tryCatch(withCallingHandlers({
    model <- vars::VAR(cbind(x, y), ic = "SC", lag.max = max_lag, type = "const")
    p <- as.integer(model$p)
    stage <- "Granger.unconditional"
    spectrum <- grangers::Granger.unconditional(x = x, y = y, ic.chosen = "SC", max.lag = max_lag,
                                               plot = FALSE, type.chosen = "const", p = 0)
    stopifnot(is.list(spectrum), p * 2L == length(spectrum$roots),
              isTRUE(all.equal(unname(vars::roots(model)), unname(spectrum$roots), tolerance = 1e-12)),
              all(is.finite(spectrum$Unconditional_causality_x.to.y)),
              all(is.finite(spectrum$Unconditional_causality_y.to.x)),
              isTRUE(all.equal(sum(spectrum$Unconditional_causality_x.to.y), prior$original_sum_x_to_y[i])),
              isTRUE(all.equal(sum(spectrum$Unconditional_causality_y.to.x), prior$original_sum_y_to_x[i])))
    stage <- "Breitung-Candelon"
    stopifnot(df.residual(model$varresult$y) == length(y) - 3L * p - 1L)
    test_equation(model$varresult$y, p)
  }, warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) {
    error <<- conditionMessage(e)
    NULL
  })
  if (is.null(result) && identical(stage, "Granger.unconditional") && !is.na(prior$original_error[i])) {
    stopifnot(identical(error, prior$original_error[i]))
  }
  cat(sprintf("%s %s VAR(%s) %s warnings=%d\n", stamp(), filename, p,
              if (is.na(error)) "ok" else paste(stage, error, sep = " | "), length(warnings)))
  if (length(warnings)) print(table(warnings))
  row <- data.frame(bc_var_order = p, bc_tested_hypotheses = if (is.null(result)) NA_integer_ else
                      if (p <= 2L) 1L else length(frequency),
                    bc_predicted = if (is.null(result)) NA else any(result$reject),
                    bc_min_p_raw = if (is.null(result)) NA_real_ else min(result$p_raw),
                    bc_min_p_adjusted = if (is.null(result)) NA_real_ else min(result$p_adjusted),
                    bc_rejected_frequencies = if (is.null(result)) NA_character_ else
                      paste(formatC(result$frequency_cycles_per_sample[result$reject], format = "f", digits = 2),
                            collapse = ";"),
                    bc_failed_stage = if (is.na(error)) NA_character_ else stage,
                    bc_error = error, bc_warning_count = length(warnings),
                    bc_warnings = paste(unique(warnings), collapse = " | "))
  list(row = row, frequencies = if (!is.null(result)) cbind(filename, result))
}

results <- lapply(seq_along(files), evaluate)
predictions <- cbind(prior[, c("filename", "regime", "n", "actual", "original_predicted", "original_error",
                               "bootstrap_predicted", "bootstrap_pointwise_predicted", "bootstrap_error")],
                     do.call(rbind, lapply(results, "[[", "row")))
points <- do.call(rbind, lapply(results, "[[", "frequencies"))
write.csv(predictions, file.path(out, "predictions.csv"), row.names = FALSE)
write.csv(points, file.path(out, "frequency_tests.csv"), row.names = FALSE)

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
             coverage = mean(present), tp = tp, fp = fp, tn = tn, fn = fn,
             accuracy = if (n) (tp + tn) / n else NA_real_,
             binary_f1 = if (n) class_f1(tp) else NA_real_,
             macro_f1 = if (n) mean(c(class_f1(tp), class_f1(tn))) else NA_real_,
             false_positive_rate = if (fp + tn) fp / (fp + tn) else NA_real_)
}
methods <- c(bc = "bc_predicted", original = "original_predicted", bootstrap = "bootstrap_predicted",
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
recalculated <- metrics[metrics$scope == "available" & metrics$method != "bc", names(prior_metrics)]
reference <- prior_metrics[prior_metrics$scope == "available", ]
stopifnot(isTRUE(all.equal(recalculated, reference, check.attributes = FALSE)),
          nrow(points) == length(frequency) * sum(!is.na(predictions$bc_predicted)),
          identical(unname(tools::md5sum(provenance$path)), provenance$md5))
write.csv(metrics, file.path(out, "metrics.csv"), row.names = FALSE)
cat("\nVerified prior confusion counts and metrics from stored predictions.\n")
cat("Largest Wald F discrepancy against independent restricted-regression F:",
    max(points$abs_f_difference), "\n")
print(with(predictions, table(regime, bc_var_order, useNA = "ifany")))
print(metrics[metrics$scope == "paired", ], row.names = FALSE)
cat(stamp(), "Finished.", sum(!is.na(predictions$bc_predicted)), "of", nrow(predictions),
    "scored;", sum(!is.na(predictions$bc_error)), "errors;", sum(paired), "paired.\n")
