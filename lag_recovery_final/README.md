# MB-VLGC lag-trajectory recovery

See [Findings](findings.md) for the numerical comparison and interpretation.

## Data and truth

- **Frozen benchmark.** All 150 causal pairs across basic fixed lag, broadband fixed lag, scaled single-source variable lag, multifrequency fixed lag and multifrequency variable lag. The 150 independent controls have no causal lag trajectory. All 300 frozen MAT hashes and the authoritative notebook hash were checked. The frozen MB-VLGC exports cover 300 causal dataset-band combinations. Basic, scaled variable and the proportion experiment use the notebook's unfiltered route.
- **Fixed lag.** The basic and broadband generators define source `t - d` from `t = d` onward. The multifrequency generator defines one such map for each clean sinusoidal source component. It sums the delayed components into Y and adds noise. Its observed X also contains additive noise. Both bands of the broadband fixed-lag generator can be scored against its common delay because the coupling acts on the entire observed X, including its broadband source noise. The high band contains no designed 1–50 Hz carrier. Its effective filter range is 81–118.75 Hz after the notebook's Nyquist safeguard.
- **Variable lag.** Used the saved MAT source indices and cross-checked them against the saved delays and generator schedules. For the scaled R generator with base lag `b`, raw one-based inclusive hold bounds `start:end` map to zero-based targets `[start-b-1, end-b)`. The held source becomes `fixed-b-1`. Exact equality of Y to the mapped X was checked throughout every scaled hold. The multifrequency generator holds one source sample per component at `hold_start - base_delay` over its own half-open interval and then resumes the base-lag mapping.
- **Proportion experiment.** Used all 180 existing causal pairs, with 15 Gaussian and 15 AR(1) source realizations repeated across six conditions. Checked the saved CSV against the MAT source maps and verified the Y-minus-noise identity using saved prehistory. The archive provides ground-truth trajectories and regression summaries. The script captures missing MB-VLGC trajectories by calling the existing unfiltered estimator and verifies order, row count and BIC ratio against the archived results. This supplementary experiment reuses sources across conditions and is summarized separately.

The fixed maps are reconstructed from frozen metadata and the original generator's index rule. Variable maps were available for every component. Targets linked to unobserved prehistory are outside scoring support. The exported source indices retain that prehistory information.

## Lag convention and regression indexing

All target and source indices are zero-based observed-array positions, and a delay is `t - source_index` in samples. Positive values mean X leads Y. At 250 Hz, one sample is 4 ms.

| Stage | What is measured |
| --- | --- |
| Raw DTW | The last X index aligned to each Y index by the notebook's DTW path, converted to a signed lag. The inclusive path bound is the nonnegative alignment CCF peak. Raw DTW is absent when the notebook bypasses the path after a negative peak. |
| Selected | The emitted `opt_index_vec`. The notebook compares the CCF and clipped DTW candidates using pointwise amplitude error, flips X for a negative correlation value, and favors CCF on a tie. A negative peak leaves the signed CCF candidate in the output and forwards unwarped X. |
| Effective | The source actually attached to the **first** X regressor on fitted rows. If the selected mean delay is positive, pre-shifting X by one cancels the one-step regression shift, so the effective lag is the selected lag at `t`. At zero mean it is `1 + selected[t-1]`. In the notebook's negative-peak branch it is zero because unwarped X is pre-shifted and the regressor reads X at `t`. In native R the negative-peak branch instead supplies a constant zero vector, so a source lag is undefined. |

The automatic regression order `p` sets model history and the first fitted target row `t = p`. For a shifted warped series, regressor `j` reads the alignment at `t-j+1`. For an unshifted series it reads the alignment at `t-j`. Later regressors use distinct X source positions, so the metrics use the first regressor as the single effective trace. The script verified the effective rule against every frozen export after row masking and checked the actual first design-matrix column against reconstructed X values on live probes. Raw DTW and selected arrays were checked against those live frozen probes. Zero and negative estimated delays count as estimates when the source index is observed.

## Comparators and scoring

- **Broadband VLGC, notebook.** Same corrected estimator and horizon on original X and Y, scored against each relevant generator component. Reused the frozen unfiltered exports where applicable. Uses the same trace as MB-VLGC in unfiltered regimes.
- **Broadband VLGC, native R.** Additional benchmark comparator from the unchanged installed VLTimeCausality 0.1.5 implementation. Captured its native `followingRelation` result and derived the first-regressor source using its existing order and shift rules. This makes the original broadband comparator available alongside the same-estimator comparison.
- **Global and sliding CCF.** Used the notebook's Butterworth zero-phase preprocessing and the benchmark's band definitions, or original inputs on the unfiltered route. Both choose the largest absolute Pearson correlation of observed `Y[t]` and `X[t-lag]` pairs on the signed archived horizon `[-H, H]`. A tie favors the smallest absolute lag and then the smaller signed lag. The global peak gives a constant trace. The sliding peak uses a centered 101-sample window advanced by one target sample, with at least 51 observed pairs and nonzero variance. Windows clip at observation edges. The settings are fixed across regimes and independent of generator truth. The window is about 0.4 s and uses target observations on both sides of the evaluation point.
- **Errors and coverage.** MAE and RMSE are in samples and pool point errors within each regime and band. Coverage is the number of finite estimates with source indices in the observed X range divided by eligible generator targets. Effective estimates also require a fitted row. The `all` scope uses all eligible targets. `held` uses each generator's full hold interval in the component being scored, including an onset at the base delay when present. `nonbase` uses only those eligible points whose true delay differs from the base delay. Fixed regimes have no held rows. For `common` metrics, the eligible denominator is the intersection of all five first-regressor or CCF methods; read its size against the `available` denominator.
- **Band contrasts.** For each pair of carriers, subtract the lag in the second band from the lag in the first. Score that difference against the generator's simultaneous difference. `held_either` restricts to targets where either component is held. Ordering accuracy excludes equal true delays and counts an estimated tie as incorrect when truth differs.
- **Plots.** Chose the lower median dataset ordered by length and then filename within each frozen regime, before scoring. The proportion plots use the first trial by ID for each source model and show all six conditions. Gold shading marks the generator hold intervals. Out-of-range estimated sources are omitted from lines.

## Files and reproduction

- `metrics.csv` and `dataset_metrics.csv` contain aggregate and dataset-level MAE, RMSE, coverage and counts. Named source models are available for the scaled variable and proportion experiments, along with pooled rows.
- `band_contrasts.csv` and `dataset_band_contrasts.csv` quantify differences between carrier delays.
- `diagnostics.csv` records the alignment CCF peak, realized DTW cap, archived search horizon exceedance counts, effective non-past count, filters and coupling.
- `trajectories/*.npz` stores zero-based arrays keyed by `<band>__<field>`, with source, truth, held and eligible fields alongside the estimates. Estimate prefixes are `mb`, `bb`, `native`, `global_ccf` and `sliding_ccf`. Effective pre-fit entries and unavailable estimates use NaN. The estimates can be rescored independently from these arrays.
- `inputs.csv`, `reused_exports.csv`, `verification.json`, `plot_examples.csv` and `run.log` record data provenance, checks and example selection. The raw R alignment export is `native_vlgc.csv.gz`.
- `config.json`, `evaluate.py` and `export_native.R` reproduce the evaluation. Run from the original repository root with the existing environment and R packages `VLTimeCausality` and `R.matlab`.

```sh
mkdir -p /tmp/lag-recovery-cache /tmp/lag-recovery-mpl
PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=/tmp/lag-recovery-cache \
MPLCONFIGDIR=/tmp/lag-recovery-mpl OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
venv/bin/python lag_recovery_final/evaluate.py
```
