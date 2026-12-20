# Fit the shared GC/GG VAR and reuse the validated BC test implementation.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
out <- args[1]
cfg <- jsonlite::fromJSON("real_world_classics/config.json", simplifyVector = FALSE)
settings <- cfg$gg
stopifnot(as.character(getRversion()) == settings$r_version)
for (pkg in names(settings$package_versions)) {
  stopifnot(as.character(packageVersion(pkg)) == settings$package_versions[[pkg]])
  invisible(loadNamespace(pkg))
}
do.call(RNGkind, settings$rng)
frequency <- seq.int(settings$bc_grid_indices[[1]], settings$bc_grid_indices[[2]]) /
  settings$bc_grid_denominator
alpha <- cfg$alpha
bc <- new.env()
bc$frequency <- frequency
bc$alpha <- alpha
for (expr in parse("granger_geweke_bc_audit/run.R")) {
  if (is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
      as.character(expr[[2L]])[1] %in% c("restriction_basis", "test_equation")) eval(expr, bc)
}
stopifnot(is.function(bc$test_equation))
inputs <- read.csv(file.path(out, "inputs.csv"))
dir.create(file.path(out, "gg_curves"), showWarnings = FALSE)

# The verified GG strength reconstruction used in gg_component_validation/a_gg/strength.R.
spectral_values <- function(model, f) {
  A <- vars::Acoef(model)
  S <- summary(model)$covres
  rho2 <- S[1, 2]^2 / (S[1, 1] * S[2, 2])
  stopifnot(all(is.finite(S)), all(diag(S) > 0), rho2 < 1)
  a <- vapply(A, function(x) as.vector(x), numeric(4))
  Af <- c(1, 0, 0, 1) - a %*% exp(-2i * pi * outer(seq_along(A), f))
  h11 <- Af[4, ]; h21 <- -Af[2, ]; h12 <- -Af[3, ]; h22 <- Af[1, ]
  n21 <- Mod(h21)^2 * S[1, 1] / (Mod(h22 + h21 * S[1, 2] / S[2, 2])^2 * S[2, 2])
  n12 <- Mod(h12)^2 * S[2, 2] / (Mod(h11 + h12 * S[1, 2] / S[1, 1])^2 * S[1, 1])
  stopifnot(all(is.finite(c(n21, n12))))
  data.frame(frequency = f, native_forward = log1p(n21), native_reverse = log1p(n12),
             gg_forward = log1p((1 - rho2) * n21), gg_reverse = log1p((1 - rho2) * n12))
}

eq_tests <- function(equation, source, p) {
  lag_terms <- paste0(source, ".l", seq_len(p))
  model_data <- model.frame(equation)
  design <- as.matrix(model_data[names(coef(equation))])
  target <- model.response(model_data)
  reduced <- lm.fit(design[, !colnames(design) %in% lag_terms, drop = FALSE], target)
  rss1 <- sum(residuals(equation)^2)
  rss0 <- sum(reduced$residuals^2)
  f <- (rss0 - rss1) / rss1 * df.residual(equation) / p
  data.frame(gc_f = f, gc_p = pf(f, p, df.residual(equation), lower.tail = FALSE),
             gc_df_num = p, gc_df_den = df.residual(equation))
}

run_fit <- function(i, cap, fixed, seed) {
  input <- inputs[i, ]
  case <- cfg$cases[[input$case]]
  d <- read.csv(file.path(out, "inputs", input$filename))
  stopifnot(nrow(d) == input$n, identical(names(d), c("x", "y")), all(is.finite(as.matrix(d))))
  fit_id <- paste(input$case, input$variant, if (fixed) "fixed3" else paste0("SC", cap), sep = "_")
  notices <- character()
  capture <- function(expr) tryCatch(withCallingHandlers(expr, warning = function(w) {
    notices <<- c(notices, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) e)
  p <- if (fixed) settings$fixed_benchmark_order else 0L
  started <- proc.time()[["elapsed"]]
  fit <- capture({
    model <- if (fixed) vars::VAR(d, p = p, type = settings$type) else
      vars::VAR(d, lag.max = cap, ic = settings$order_selection, type = settings$type)
    observed <- grangers::Granger.unconditional(
      d$x, d$y, ic.chosen = settings$order_selection, max.lag = cap,
      plot = FALSE, type.chosen = settings$type, p = p)
    stopifnot(is.list(observed), identical(observed$n, nrow(d)), model$p >= 1L)
    max_root <- max(vars::roots(model))
    stopifnot(abs(max_root - max(Mod(observed$roots))) < 1e-10)
    S <- summary(model)$covres
    edges <- unlist(case$partitions)
    f_native <- observed$frequency
    dense <- sort(unique(c(seq(0, 0.5, length.out = 1001L), edges, f_native, frequency)))
    curves <- spectral_values(model, dense)
    parity <- max(abs(curves$native_forward[match(f_native, dense)] -
                       observed$Unconditional_causality_x.to.y),
                  abs(curves$native_reverse[match(f_native, dense)] -
                       observed$Unconditional_causality_y.to.x))
    stopifnot(parity < 1e-10)
    set.seed(seed)
    native <- capture(grangers::Granger.inference.unconditional(
      d$x, d$y, ic.chosen = settings$order_selection, max.lag = cap,
      plot = FALSE, type.chosen = settings$type, p = p,
      nboots = settings$bootstrap_reps, conf = settings$bootstrap_conf, bp = NULL, ts_boot = 1))
    valid_native <- is.list(native) && isTRUE(native$stat_yes == 1L) &&
      identical(native$frequency, f_native) && native$nboots == settings$bootstrap_reps
    port_lag <- max(10L, model$p + 4L)
    port <- capture(vars::serial.test(model, lags.pt = port_lag, type = "PT.adjusted")$serial$p.value)
    if (inherits(port, "error")) port <- NA_real_
    diag <- data.frame(fit_id, case = input$case, variant = input$variant, n = nrow(d),
      order_rule = if (fixed) "fixed" else "SC", cap, var_order = model$p, max_root,
      stable = max_root < 1, portmanteau_lag = port_lag, portmanteau_p = port,
      sigma_xx = S[1, 1], sigma_xy = S[1, 2], sigma_yy = S[2, 2],
      native_spectrum_max_error = parity, seed, bootstrap_reps = settings$bootstrap_reps,
      native_inference_status = if (valid_native) "ok" else "failed",
      native_error = if (inherits(native, "error")) conditionMessage(native) else
        if (valid_native) "" else "Native gate or invalid inference output",
      bootstrap_unstable_share = if (valid_native) native$non_stationarity_rate else NA_real_,
      bootstrap_mean_order = if (valid_native) native$delay_mean else NA_real_,
      status = "ok", error = "")
    coefficients <- do.call(rbind, lapply(names(model$varresult), function(eq) {
      b <- coef(model$varresult[[eq]])
      data.frame(fit_id, equation = eq, term = names(b), coefficient = unname(b))
    }))
    gc_gg <- list()
    for (direction in c("forward", "reverse")) {
      target <- if (direction == "forward") "y" else "x"
      source <- if (direction == "forward") "x" else "y"
      suffix <- paste0(source, ".to.", target)
      eq <- model$varresult[[target]]
      gc <- eq_tests(eq, source, model$p)
      # The validated BC code uses x.l names. Swap both series before fitting the reverse VAR.
      swapped <- if (direction == "forward") model else {
        rev_fit <- vars::VAR(data.frame(x = d$y, y = d$x), p = model$p, type = settings$type)
        stopifnot(isTRUE(all.equal(unname(residuals(eq)), unname(residuals(rev_fit$varresult$y)),
                                  tolerance = 1e-10)))
        rev_fit
      }
      tests <- bc$test_equation(swapped$varresult$y, model$p)
      # lmtest's vector method takes source first, target second.
      reference <- lmtest::grangertest(d[[source]], d[[target]], order = model$p)
      stopifnot(abs(reference[2, "F"] - gc$gc_f) < 1e-8 * max(1, gc$gc_f))
      gg <- curves[[paste0("gg_", direction)]]
      points <- data.frame(tests, fit_id, direction, cycles_per_unit = frequency * case$sampling_rate,
                           gg = gg[match(frequency, dense)])
      write.csv(points, file.path(out, "gg_curves", paste0(fit_id, "_", direction, "_bc.csv")), row.names = FALSE)
      native_grid <- dense %in% f_native
      native_pointwise <- if (valid_native) dense %in% native[[paste0("freq_", suffix)]] else NA
      native_adjusted <- if (valid_native) dense %in% native[[paste0("freq_max_", suffix)]] else NA
      values <- data.frame(frequency = dense, cycles_per_unit = dense * case$sampling_rate,
                           gg, native_gg = curves[[paste0("native_", direction)]],
                           native_grid, native_pointwise, native_adjusted)
      write.csv(values, file.path(out, "gg_curves", paste0(fit_id, "_", direction, "_spectrum.csv")), row.names = FALSE)
      for (partition in c("broadband", names(case$partitions))) {
        bands <- if (partition == "broadband") list(broadband = c(0, 0.5)) else case$partitions[[partition]]
        for (band in names(bands)) {
          edges <- unlist(bands[[band]])
          b <- dense >= edges[1] & dense <= edges[2]
          analyt <- frequency >= edges[1] & frequency <= edges[2]
          v <- gg[b]
          width <- diff(edges)
          j <- which(b)[which.max(v)]
          mean <- sum(diff(dense[b]) * (head(v, -1L) + tail(v, -1L)) / 2) / width
          gc_gg[[length(gc_gg) + 1L]] <- data.frame(fit_id, case = input$case,
            variant = input$variant, direction, partition, band,
            low_cycles_per_sample = edges[1], high_cycles_per_sample = edges[2],
            gc, gc_flag = gc$gc_p <= alpha, gg_mean = mean, gg_peak = gg[j],
            gg_peak_cycles_per_sample = dense[j], gg_peak_cycles_per_unit = dense[j] * case$sampling_rate,
            bc_bins = sum(analyt), bc_positive_bins = sum(tests$reject[analyt]),
            bc_min_p_adjusted = if (any(analyt)) min(tests$p_adjusted[analyt]) else NA_real_,
            gg_bc_flag = if (any(analyt)) any(tests$reject[analyt]) else NA,
            native_bins = sum(b & native_grid),
            native_pointwise_bins = if (valid_native) sum(native_pointwise[b & native_grid]) else NA_integer_,
            native_adjusted_bins = if (valid_native) sum(native_adjusted[b & native_grid]) else NA_integer_,
            gg_native_flag = if (valid_native && any(b & native_grid)) any(native_adjusted[b & native_grid]) else NA,
            native_pointwise_threshold = if (valid_native) native[[paste0("quantile_unconditional_causality_", suffix)]] else NA_real_,
            native_adjusted_threshold = if (valid_native) native[[if (target == "y") "q_max_y" else "q_max_x"]] else NA_real_)
        }
      }
    }
    list(diag = diag, gc_gg = do.call(rbind, gc_gg), coefficients = coefficients)
  })
  elapsed <- proc.time()[["elapsed"]] - started
  if (inherits(fit, "error")) {
    fit <- list(diag = data.frame(fit_id, case = input$case, variant = input$variant, n = nrow(d),
      order_rule = if (fixed) "fixed" else "SC", cap, status = "failed", error = conditionMessage(fit)))
  }
  fit$diag$warnings <- paste(unique(notices), collapse = " | ")
  fit$diag$elapsed_s <- elapsed
  cat(format(Sys.time(), tz = "Asia/Bangkok", usetz = TRUE), fit_id, fit$diag$status, fit$diag$error,
      round(elapsed, 3), "s\n")
  flush.console()
  fit
}

jobs <- do.call(rbind, lapply(seq_len(nrow(inputs)), function(i) {
  data.frame(i, cap = c(inputs$horizon_primary[i], inputs$horizon_alternative[i], 3L),
             fixed = c(FALSE, FALSE, TRUE))
}))
runs <- parallel::mclapply(seq_len(nrow(jobs)), function(j) {
  run_fit(jobs$i[j], jobs$cap[j], jobs$fixed[j], settings$seed_base + j)
}, mc.cores = 3L, mc.set.seed = FALSE, mc.preschedule = FALSE)
all_diags <- unique(unlist(lapply(runs, function(r) names(r$diag))))
diags <- lapply(runs, function(r) {
  x <- r$diag
  for (nm in setdiff(all_diags, names(x))) x[[nm]] <- NA
  x[all_diags]
})
for (item in c("diag", "gc_gg", "coefficients")) {
  rows <- if (item == "diag") diags else lapply(runs, `[[`, item)
  write.csv(do.call(rbind, rows), file.path(out, paste0(item, ".csv")), row.names = FALSE)
}

stationarity <- do.call(rbind, lapply(which(inputs$case == "chickegg"), function(i) {
  d <- read.csv(file.path(out, "inputs", inputs$filename[i]))
  do.call(rbind, lapply(names(d), function(v) {
    a <- tseries::adf.test(d[[v]], k = 3L)
    k <- tseries::kpss.test(d[[v]], null = "Trend")
    data.frame(variant = inputs$variant[i], series = v, adf_trend_lags = 3L,
               adf_p = a$p.value, kpss_trend_p = k$p.value)
  }))
}))
write.csv(stationarity, file.path(out, "chickegg_stationarity.csv"), row.names = FALSE)
print(sessionInfo())
stopifnot(all(vapply(runs, function(r) r$diag$status == "ok", logical(1))))
