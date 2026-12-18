# One observed VAR per frozen pair, both directions, no bootstrap or order tuning.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L)
root <- normalizePath(args[1])
out <- normalizePath(args[2])
workers <- as.integer(args[3])
inputs <- read.csv(file.path(out, "inputs.csv"), colClasses = c(case_id = "character"))
stopifnot(nrow(inputs) == 240L, table(inputs$dataset)[["camels"]] == 30L,
          table(inputs$dataset)[["synthetic"]] == 210L, !anyDuplicated(inputs$case_id),
          as.character(packageVersion("vars")) == "1.6.1",
          as.character(packageVersion("grangers")) == "0.1.0",
          as.character(packageVersion("R.matlab")) == "3.7.0")
for (pkg in c("vars", "R.matlab")) invisible(loadNamespace(pkg))
print(sessionInfo())
dir.create(file.path(out, "curves"), showWarnings = FALSE)

analyze <- function(i) {
  d <- inputs[i, ]
  path <- file.path(root, d$path)
  id <- d$case_id
  notices <- character()
  start <- proc.time()[["elapsed"]]
  attempted <- FALSE
  result <- tryCatch(withCallingHandlers({
    xy <- if (d$dataset == "synthetic") {
      mat <- R.matlab::readMat(path)
      cbind(x = as.vector(mat$x), y = as.vector(mat$y))
    } else as.matrix(read.csv(path))
    stopifnot(nrow(xy) == d$n, identical(colnames(xy), c("x", "y")), all(is.finite(xy)))
    attempted <- TRUE
    model <- vars::VAR(xy, type = "const", lag.max = d$max_lag, ic = "SC")
    A <- vars::Acoef(model)
    S <- summary(model)$covres
    rho2 <- S[1, 2]^2 / (S[1, 1] * S[2, 2])
    stopifnot(all(is.finite(S)), all(diag(S) > 0), rho2 < 1)
    f_native <- spec.pgram(xy[, 2], plot = FALSE)$freq
    edges <- if (d$dataset == "synthetic") c(0, 1, 1.25, 20, 60, 100, 125) / 250 else
      c(0, 1/240, 1/30, 1/10, 1/3, 1/2)
    f <- sort(unique(c(f_native, edges)))
    # Use adjugate entries of A(f). The common determinant cancels from each ratio.
    a <- vapply(A, function(x) as.vector(x), numeric(4))
    Af <- c(1, 0, 0, 1) - a %*% exp(-2i * pi * outer(seq_along(A), f))
    h11 <- Af[4, ]; h21 <- -Af[2, ]; h12 <- -Af[3, ]; h22 <- Af[1, ]
    native21 <- Mod(h21)^2 * S[1, 1] / (Mod(h22 + h21 * S[1, 2] / S[2, 2])^2 * S[2, 2])
    native12 <- Mod(h12)^2 * S[2, 2] / (Mod(h11 + h12 * S[1, 2] / S[1, 1])^2 * S[1, 1])
    stopifnot(all(is.finite(c(native21, native12))))
    curves <- data.frame(f_cycles_per_sample = f, on_native_grid = f %in% f_native,
                         native_x_to_y = log1p(native21), native_y_to_x = log1p(native12),
                         gg_x_to_y = log1p((1-rho2) * native21), gg_y_to_x = log1p((1-rho2) * native12))
    z <- gzfile(file.path(out, "curves", paste0(id, ".csv.gz")), "wt")
    write.csv(curves, z, row.names = FALSE)
    close(z)
    terms <- data.frame(case_id = id, equation = rep(c("x", "y"), each = 2 * model$p + 1L),
                        term = rep(rownames(coef(model)[[1]]), 2L),
                        coefficient = c(coef(model)[[1]][,1], coef(model)[[2]][,1]))
    row <- data.frame(case_id = id, var_order = model$p, deterministic = model$type,
                      max_root = max(vars::roots(model)), rho2 = rho2,
                      sigma_xx = S[1,1], sigma_xy = S[1,2], sigma_yy = S[2,2],
                      native_grid_bins = length(f_native), native_grid_min = min(f_native),
                      native_grid_max = max(f_native), status = "ok", error = "")
    list(row = row, terms = terms)
  }, warning = function(w) {
    notices <<- c(notices, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(err) {
    list(row = data.frame(case_id = id, var_order = NA_integer_, deterministic = NA_character_,
                          max_root = NA_real_, rho2 = NA_real_, sigma_xx = NA_real_, sigma_xy = NA_real_,
                          sigma_yy = NA_real_, native_grid_bins = NA_integer_, native_grid_min = NA_real_,
                          native_grid_max = NA_real_, status = "failed", error = conditionMessage(err)),
         terms = NULL)
  })
  result$row$fit_attempted <- attempted
  result$row$warnings <- paste(unique(notices), collapse = " | ")
  result$row$elapsed_s <- proc.time()[["elapsed"]] - start
  cat(id, result$row$status, result$row$elapsed_s, result$row$error, "\n")
  flush.console()
  result
}

results <- parallel::mclapply(seq_len(nrow(inputs)), analyze, mc.cores = workers)
stopifnot(all(vapply(results, is.list, logical(1))))
write.csv(do.call(rbind, lapply(results, `[[`, "row")), file.path(out, "model_fits.csv"), row.names = FALSE)
write.csv(do.call(rbind, lapply(results, `[[`, "terms")), file.path(out, "var_coefficients.csv"), row.names = FALSE)
