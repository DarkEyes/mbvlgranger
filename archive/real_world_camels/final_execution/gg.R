# Preserve the installed package's model selection, bootstrap and thresholds.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% c(4L, 5L))
cfg <- jsonlite::fromJSON(args[1])
settings <- cfg$gg
input <- args[2]
out <- args[3]
workers <- as.integer(args[4])
fixture <- length(args) == 5L && identical(args[5], "--fixture")
stopifnot(workers >= 1L, identical(packageDescription("grangers", fields = "Version"), settings$version),
          identical(packageDescription("vars", fields = "Version"), settings$vars_version),
          identical(packageDescription("tseries", fields = "Version"), settings$tseries_version),
          identical(paste(R.version$major, R.version$minor, sep = "."), settings$R_version))
invisible(loadNamespace("grangers"))
do.call(RNGkind, as.list(settings$rng))
paths <- sort(list.files(input, pattern = "\\.csv$", full.names = TRUE), method = "radix")
gauges <- tools::file_path_sans_ext(basename(paths))
if (!fixture) stopifnot(identical(gauges, sort(cfg$selection$cohort$gauge_id, method = "radix")))
stopifnot(length(paths) > 0L, !anyDuplicated(gauges))
dir.create(out, showWarnings = FALSE, recursive = TRUE)

analyze <- function(i) {
  gauge <- gauges[i]
  d <- read.csv(paths[i])
  stopifnot(identical(names(d), c("x", "y")), all(is.finite(as.matrix(d))))
  if (!fixture) stopifnot(nrow(d) == cfg$support$fit_days)
  seed <- settings$seed_base + i
  set.seed(seed)
  notices <- character()
  capture <- function(expr) {
    tryCatch(withCallingHandlers(expr, warning = function(w) {
      notices <<- c(notices, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) structure(list(error = conditionMessage(e)), class = "gg_error"))
  }
  start <- proc.time()[["elapsed"]]
  spectrum <- capture(grangers::Granger.unconditional(
    d$x, d$y, ic.chosen = settings$ic, max.lag = settings$max_lag, plot = FALSE,
    type.chosen = settings$type, p = settings$p))
  order <- capture(vars::VAR(cbind(x = d$x, y = d$y), ic = settings$ic,
    lag.max = settings$max_lag, type = settings$type)$p)
  native <- capture(grangers::Granger.inference.unconditional(
    d$x, d$y, ic.chosen = settings$ic, max.lag = settings$max_lag, plot = FALSE,
    type.chosen = settings$type, p = settings$p, nboots = settings$nboots,
    conf = settings$conf, bp = settings$bp, ts_boot = settings$ts_boot))
  valid_spectrum <- is.list(spectrum) && !inherits(spectrum, "gg_error") &&
    length(spectrum$frequency) > 0L && spectrum$n == nrow(d) &&
    all(is.finite(c(spectrum$frequency, spectrum$Unconditional_causality_x.to.y,
                    spectrum$Unconditional_causality_y.to.x, spectrum$roots)))
  valid_inference <- is.list(native) && !inherits(native, "gg_error") &&
    valid_spectrum && isTRUE(native$stat_yes == 1L) &&
    identical(native$frequency, spectrum$frequency) && native$nboots == settings$nboots &&
    native$n == nrow(d)
  elapsed <- proc.time()[["elapsed"]] - start
  error_text <- function(result, fallback) {
    if (inherits(result, "gg_error")) result$error else if (is.character(result)) {
      paste(result, collapse = " ")
    } else fallback
  }
  rows <- list()
  for (direction in c("P_to_Q", "Q_to_P")) {
    forward <- direction == "P_to_Q"
    suffix <- if (forward) "x.to.y" else "y.to.x"
    values <- if (valid_spectrum) spectrum[[paste0("Unconditional_causality_", suffix)]] else numeric()
    frequency <- if (valid_spectrum) spectrum$frequency else numeric()
    point <- if (valid_inference) frequency %in% native[[paste0("freq_", suffix)]] else rep(NA, length(frequency))
    adjusted <- if (valid_inference) frequency %in% native[[paste0("freq_max_", suffix)]] else rep(NA, length(frequency))
    if (valid_spectrum) {
      spectral_rows <- data.frame(gauge_id = gauge, direction, cycles_per_day = frequency,
                                   gg = values, native_pointwise = point, native_bonferroni = adjusted)
      write.csv(spectral_rows, file.path(out, paste0(gauge, "_", direction, "_spectrum.csv")), row.names = FALSE)
    }
    bands <- cfg$representations[c("high", "low", "broadband")]
    for (band in names(bands)) {
      edges <- bands[[band]]$cycles_per_day
      use <- if (is.null(edges)) rep(TRUE, length(frequency)) else frequency >= edges[1] & frequency <= edges[2]
      peak <- if (any(use)) which(use)[which.max(values[use])] else NA_integer_
      rows[[length(rows) + 1L]] <- data.frame(
        gauge_id = gauge, direction, band, seed, input_days = nrow(d),
        spectrum_status = if (valid_spectrum) "ok" else "failed",
        inference_status = if (valid_inference) "ok" else "failed",
        var_order = if (inherits(order, "gg_error")) NA_integer_ else order,
        max_root = if (valid_spectrum) max(Mod(spectrum$roots)) else NA_real_,
        frequency_count = sum(use), mean_gg = if (any(use)) mean(values[use]) else NA_real_,
        peak_gg = if (any(use)) values[peak] else NA_real_,
        peak_cycles_per_day = if (any(use)) frequency[peak] else NA_real_,
        pointwise_bins = if (valid_inference) sum(point[use]) else NA_integer_,
        bonferroni_bins = if (valid_inference) sum(adjusted[use]) else NA_integer_,
        native_pointwise_any = if (valid_inference && any(use)) any(point[use]) else NA,
        native_bonferroni_any = if (valid_inference && any(use)) any(adjusted[use]) else NA,
        pointwise_cutoff = if (valid_inference) native[[paste0("quantile_unconditional_causality_", suffix)]] else NA_real_,
        bonferroni_cutoff = if (valid_inference) native[[if (forward) "q_max_y" else "q_max_x"]] else NA_real_,
        nonstationarity_rate = if (valid_inference) native$non_stationarity_rate else NA_real_,
        mean_bootstrap_order = if (valid_inference) native$delay_mean else NA_real_,
        spectrum_error = if (valid_spectrum) NA_character_ else error_text(spectrum, "Invalid spectrum"),
        inference_error = if (valid_inference) NA_character_ else error_text(native, "Invalid or unavailable native inference"),
        warnings = paste(unique(notices), collapse = " | "), elapsed_s = elapsed)
    }
  }
  result <- do.call(rbind, rows)
  file <- file.path(out, paste0(gauge, "_bands.csv"))
  write.csv(result, paste0(file, ".tmp"), row.names = FALSE)
  stopifnot(file.rename(paste0(file, ".tmp"), file))
  cat(sprintf("%s  %s  spectrum=%s inference=%s  %.2f s\n",
              format(Sys.time(), tz = "UTC", usetz = TRUE), gauge, valid_spectrum, valid_inference, elapsed))
  flush.console()
  result
}
results <- parallel::mclapply(seq_along(paths), analyze, mc.cores = workers,
                              mc.set.seed = FALSE, mc.preschedule = FALSE)
stopifnot(all(vapply(results, is.data.frame, logical(1))))
write.csv(do.call(rbind, results), file.path(out, "gg_bands.csv"), row.names = FALSE)
print(sessionInfo())
