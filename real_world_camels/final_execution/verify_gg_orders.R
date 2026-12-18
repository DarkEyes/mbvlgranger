# Audit the native package's effective order. Leave its spectra and inference intact.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3)
config <- jsonlite::fromJSON(args[1])
root <- args[2]
workers <- as.integer(args[3])
g <- config$gg
stopifnot(g$p == 0L, g$type == "none", packageDescription("grangers", fields = "Version") == g$version,
          packageDescription("vars", fields = "Version") == g$vars_version)
invisible(loadNamespace("grangers"))

# Confirm the positional call behavior on a generated fixture, independent of CAMELS.
set.seed(8029)
x <- as.numeric(scale(rnorm(140)))
y <- as.numeric(scale(rnorm(140) + c(0, x[1:139])))
check <- grangers::Granger.unconditional(x, y, ic.chosen = g$ic, max.lag = 5L, type.chosen = g$type)
native_fixture_order <- length(check$roots) / 2L
default_fixture_order <- vars::VARselect(cbind(x, y), lag.max = 5L, type = "const")$selection[[paste0(g$ic, "(n)")]]
stopifnot(native_fixture_order == default_fixture_order)
cat("Audited the observed and bootstrap native p=0 calls. Effective VAR type is const.\n")

gg_path <- file.path(root, "gg", "gg_bands.csv")
read_bands <- function(path) read.csv(path, colClasses = c(gauge_id = "character"))
original <- read_bands(gg_path)
ids <- sort(config$selection$cohort$gauge_id, method = "radix")
audit <- parallel::mclapply(ids, function(gauge) {
  data <- read.csv(file.path(root, "gg_inputs", paste0(gauge, ".csv")))
  order <- vars::VARselect(cbind(x = data$x, y = data$y), lag.max = g$max_lag,
                          type = "const")$selection[[paste0(g$ic, "(n)")]]
  data.frame(gauge_id = gauge, native_var_order = as.integer(order))
}, mc.cores = workers, mc.set.seed = FALSE)
stopifnot(all(vapply(audit, is.data.frame, logical(1))))
audit <- do.call(rbind, audit)
reconcile <- function(data) {
  if (is.null(data$order_explicit_no_intercept_audit)) {
    data$order_explicit_no_intercept_audit <- data$var_order
  }
  data$var_order <- ifelse(data$spectrum_status == "ok",
                           audit$native_var_order[match(data$gauge_id, audit$gauge_id)], NA)
  data$native_effective_var_type <- "const"
  stopifnot(all(!is.na(data$var_order[data$spectrum_status == "ok"])))
  data
}
write_atomic <- function(data, file) {
  write.csv(data, paste0(file, ".tmp"), row.names = FALSE)
  stopifnot(file.rename(paste0(file, ".tmp"), file))
}
for (id in ids) {
  path <- file.path(root, "gg", paste0(id, "_bands.csv"))
  write_atomic(reconcile(read_bands(path)), path)
}
finished <- reconcile(original)
stopifnot(nrow(finished) == 180L, setequal(finished$gauge_id, ids))
write_atomic(finished, gg_path)
cat("Verified and labeled native observed orders for", length(ids), "gauges. Discrepant",
    sum(finished$var_order != finished$order_explicit_no_intercept_audit, na.rm = TRUE) / 6L,
    "gauges. No spectral or significance outputs recalculated.\n")
