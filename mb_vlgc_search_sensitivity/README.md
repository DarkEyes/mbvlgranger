# Independent review bundle

Start with [Findings](findings.md) and [historical provenance](historical_provenance.md). [Configurations](configurations.json) records effective settings, named bands, decision rules and the code fingerprint. Individual effective filter edges and regression orders are in the paired fit table.

## Reproduction

Run the following from the extracted directory with Python 3.12 and the pinned [dependencies](requirements.txt). All needed synthetic inputs, notebook definitions, frozen archived predictions, exact fixed-delay restricted exports and three original local case files are included. `prepare.py` documents how these were gathered from the original workspace and is unnecessary for the extracted bundle.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmark.py
python history.py
python june04_fingerprint.py
python real_cases.py
python summarize.py
```

`benchmark.py` checks every bundled source hash and each frozen dataset MD5. Signed predictions are the frozen benchmark's MB-VLGC rows, which agree with the archived integrated verification. Archived timing is recalculated from the hybrid trace and fitted regression order. A live signed probe from each regime verifies the recorded alignment, fit and decision against the current notebook. The restricted fixed multifrequency rows reuse the previous factorial's exact `wide_25_nonnegative` cell. Its notebook snapshot, inputs, thresholds, fixed horizon, filter, forward-only route and fitted orders were verified. Five prespecified cases were cross-checked live. The other 270 restricted cases were evaluated directly. The direct unfiltered and banded routes both pass the search flag into the analyzer. The optional noise-aware broadband helper in cell 7 has no search-flag parameter and calls the analyzer without one. Every tested configuration disables that route.

Paired confidence intervals use 20,000 percentile bootstrap draws with seed 20261214. The same realizations are resampled in both modes within each synthetic regime, preserving the panel composition. Intervals are pointwise. Exact two-sided McNemar tests use paired discordant counts. Classification metrics use both labels for macro-F1, zero for undefined positive-class precision/F1 and missing values for an absent class's sensitivity or specificity. Single-class regime accuracy is the primary regime-level readout. The panels reuse the same controls and do not constitute independent replications.

Timing reconstructs the source index for every X column in each unrestricted OLS design, checking the reconstructed values against live model matrices and the archived first-column offsets. Those indices describe the estimator's sampled input sequence after any zero-phase filtering. The combined causal test differs by route. A banded fit uses the Fisher combined p-value, while the unfiltered route uses the BIC-ratio decision. The per-band and unfiltered diagnostic significance column is the union of the F-test and BIC threshold flags.

| Deliverable | Files |
|---|---|
| Detection metrics and intervals | `results/detection_metrics.csv`, `results/paired_detection_intervals.csv`, `results/disagreements.csv` |
| Per-dataset predictions | `results/predictions.csv`, `results/disagreeing_predictions.csv` |
| Band significance and predictor timing | `results/band_fits_and_timing.csv`, `results/band_significant_counts.csv`, `results/timing_summary.csv`, `results/controls_branch_diagnostics.csv` |
| June 3 reproduction and isolation | `results/june03_per_band.csv`, `results/june03_lag_summary.csv`, `results/june03_paired_effects.csv`, `results/june03_trajectories/*.npz` |
| Bridge to the frozen lag results | `results/history_bridge_per_band.csv`, `results/history_bridge_summary.csv` |
| November provenance and June 4 candidate | `historical_provenance.md`, `november_sources.txt`, `results/june04_fingerprint_*.csv`, `results/november_archive_fingerprints.csv` |
| Original local real-world cases | `results/real_case_predictions.csv`, `results/real_case_band_fits.csv`, `results/real_case_provenance.csv`, `source/original_cases/cells.json` |

Each historical trajectory NPZ contains zero-based target masks and lag arrays by frequency and variant. Raw DTW is all missing when a negative anchor bypasses it. The CCF vector is on the integer grid −20 through +20 and was shared exactly across the June 3 variants. The bridge uses earlier saved wide-band settings from the fixed-delay archive, holding the current lag metric and support constant. It compares alignment only, for which differences in significance thresholds between the two archived configurations are downstream.
