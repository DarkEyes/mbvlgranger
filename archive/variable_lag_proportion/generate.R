# Run from the repository root. Convert between observed zero-based indices and
# native one-based indices only when indexing the original-length raw arrays.
out <- "variable_lag_proportion"
cfg <- jsonlite::fromJSON(file.path(out, "config.json"))
reference <- subset(read.csv(file.path(cfg$reference, "dataset_hashes.csv")),
                    version == "original_200")
stopifnot(nrow(reference) == 60L,
          identical(unname(tools::md5sum(reference$path)), reference$md5),
          packageVersion("VLTimeCausality") == "0.1.5")
do.call(RNGkind, as.list(cfg$rng))
set.seed(cfg$paper_seed)
seeds <- runif(cfg$trials_per_model, 1000, 250000)
set.seed(cfg$block_seed)
n <- cfg$n
lag <- cfg$base_delay
size <- cfg$block_size
t <- seq_len(n) - 1L
block <- t %/% size
n_blocks <- n %/% size
stopifnot(n %% size == 0L, max(cfg$held_block_counts) == n_blocks)
permutations <- replicate(cfg$trials_per_model, sample.int(n_blocks) - 1L)

dir.create(file.path(out, "data"), showWarnings = FALSE)
datasets <- list()
maps <- list()
for (model in cfg$models) {
  for (trial in seq_len(cfg$trials_per_model)) {
    ref <- reference[reference$model == model & reference$dataset_num == trial,]
    original <- ref[ref$actual == "True",]
    independent <- ref[ref$actual == "False",]
    stopifnot(nrow(original) == 1L, nrow(independent) == 1L,
              all(ref$seed == as.integer(seeds[trial])))
    original_data <- R.matlab::readMat(original$path)
    control <- R.matlab::readMat(independent$path)

    set.seed(seeds[trial])
    z <- matrix(rnorm(2L * n), n, 2L, byrow = TRUE)
    raw_x <- raw_control_y <- numeric(n + lag)
    ar <- if (model == "ar1") cfg$ar_coefficient else 0
    for (i in seq_len(n)) {
      raw_x[i + 1L] <- ar * raw_x[i] + z[i, 1L]
      raw_control_y[i + 1L] <- ar * raw_control_y[i] + z[i, 2L]
    }
    x <- raw_x[-seq_len(lag)]
    noise <- cfg$causal_noise_sd * z[, 2L]

    # Verify the original X, its causal noise stream, and independent Y.
    raw_hold <- seq.int(original$hold_start_raw, original$hold_end_raw)
    paper_y <- cfg$coupling * raw_x[seq_len(n)] + noise
    paper_y[raw_hold - lag] <- raw_x[original$held_source_raw]
    control_y <- as.vector(control$y)
    stopifnot(identical(x, as.vector(original_data$x)),
              identical(x, as.vector(control$x)),
              identical(paper_y, as.vector(original_data$y)),
              identical(raw_control_y[-seq_len(lag)], control_y))

    pair_id <- sprintf("%s_%03d", model, trial)
    control_id <- paste0(pair_id, "_independent")
    control_path <- file.path(out, "data", paste0(control_id, ".mat"))
    R.matlab::writeMat(control_path, x = x, y = control_y, fs = cfg$fs)
    common <- data.frame(pair_id = pair_id, model = model, trial = trial,
                         paper_seed = as.integer(seeds[trial]), n = n,
                         independent_id = control_id)
    datasets[[control_id]] <- cbind(common, dataset_id = control_id, actual = FALSE,
      path = control_path, reference_md5 = independent$md5, held_blocks = "",
      hold_count = NA_integer_, nominal_hold_proportion = NA_real_,
      actual_variable_proportion = NA_real_, min_delay = NA_integer_, max_delay = NA_integer_)

    for (count in cfg$held_block_counts) {
      held_blocks <- sort(head(permutations[, trial], count))
      held <- block %in% held_blocks
      source <- ifelse(held, size * block, t) - lag
      delay <- t - source
      raw_index <- source + lag + 1L
      stopifnot(all(raw_index >= 1L & raw_index <= length(raw_x)),
                sum(delay != lag) == count * (size - 1L),
                min(delay) == lag, max(delay) == lag + (size - 1L) * (count > 0))
      y <- cfg$coupling * raw_x[raw_index] + noise
      id <- sprintf("%s_hold%02d", pair_id, count)
      path <- file.path(out, "data", paste0(id, ".mat"))
      R.matlab::writeMat(path, x = x, y = y, fs = cfg$fs,
        sourceIndices = source, delays = delay, targetNoise = noise,
        sourcePrehistory = raw_x[seq_len(lag)])
      datasets[[id]] <- cbind(common, dataset_id = id, actual = TRUE, path = path,
        reference_md5 = original$md5, held_blocks = paste(held_blocks, collapse = " "),
        hold_count = count, nominal_hold_proportion = count / n_blocks,
        actual_variable_proportion = mean(delay != lag), min_delay = min(delay), max_delay = max(delay))
      maps[[id]] <- data.frame(dataset_id = id, t = t, block = block, held_block = held,
        source_index = source, raw_r_index = raw_index, delay = delay)
    }
  }
}
datasets <- do.call(rbind, datasets)
datasets$md5 <- unname(tools::md5sum(datasets$path))
write.csv(datasets, file.path(out, "datasets.csv"), row.names = FALSE)
write.csv(do.call(rbind, maps), file.path(out, "delay_maps.csv"), row.names = FALSE)
cat("Verified original paper arrays and wrote", nrow(datasets), "unique datasets.\n")
print(sessionInfo())
