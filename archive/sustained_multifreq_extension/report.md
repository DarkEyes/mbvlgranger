# Sustained multi-frequency variable-lag experiment

Thirty new cases reproduce the frozen multi-frequency source signals, carrier frequencies, phase, amplitudes, coupling, target noise and source noise exactly. Target carrier source indices differ by design. See the [frozen protocol](protocol.md), [input hashes](inputs.csv), [carrier settings](carrier_parameters.csv) and [hold schedule](hold_schedule.csv).

## Detection and specificity

The primary panel combines 30 sustained positives and 150 independent Gaussian controls. Each method uses the same configuration rule for the positive and negative cases. MB-VLGC uses the three frequency bands on both classes. The frozen benchmark used broadband MB-VLGC for the controls. Metrics below are conditional on a scored result. Confidence intervals for individual sensitivity and specificity are Wilson intervals in [metrics.csv](metrics.csv). GC precision is undefined because it never predicted a positive. The scored fits returned no warning or failure messages.

| Method | Sensitivity | Specificity | Accuracy | Precision | Recall | Binary F1 | Class-macro F1 | Coverage | Failures |
|---|---|---|---|---|---|---|---|---|---|
| MB-VLGC old order | 23/30 | 101/150 | 0.689 | 0.319 | 0.767 | 0.451 | 0.617 | 180/180 | 0 |
| MB-VLGC automatic | 30/30 | 51/150 | 0.450 | 0.233 | 1.000 | 0.377 | 0.442 | 180/180 | 0 |
| VLGC (original) | 2/30 | 150/150 | 0.844 | 1.000 | 0.067 | 0.125 | 0.520 | 180/180 | 0 |
| GC | 0/30 | 150/150 | 0.833 | Undefined | 0.000 | 0.000 | 0.455 | 180/180 | 0 |
| TE | 13/30 | 80/150 | 0.517 | 0.157 | 0.433 | 0.230 | 0.439 | 180/180 | 0 |
| VLTE | 16/30 | 100/150 | 0.644 | 0.242 | 0.533 | 0.333 | 0.545 | 180/180 | 0 |
| PCMCI+ | 5/30 | 28/150 | 0.183 | 0.039 | 0.167 | 0.064 | 0.170 | 180/180 | 0 |
| GG-BC | 30/30 | 142/150 | 0.956 | 0.789 | 1.000 | 0.882 | 0.927 | 180/180 | 0 |

Automatic order detected 30 of 30 positives and made 99 false-positive decisions. The old rule detected 23 and made 49 false-positive decisions. Analytical GG-BC detected 30 and made 8 false-positive decisions. Median order across the 90 positive band fits was 4 for automatic and 250 for the old rule.

## Comparison with the near-fixed regime

The matched-horizon panel uses the same 30 realization seeds, the same settings and the same 150 controls as the sustained panel. Its only input change is the positive-case timing map. The historical columns reproduce the frozen H=25 regime and its original control choices, including unfiltered MB-VLGC controls. GC retains its implicit length-scaled CCF search in all columns, and TE has no explicit lag cap. Matched and historical results are separate estimands.

| Method | Sustained | Near-fixed matched H | Near-fixed frozen | Frozen controls | Sustained − matched near-fixed (pp, 95% CI) | Exact p |
|---|---|---|---|---|---|---|
| MB-VLGC old order | 23/30 | 20/30 | 30/30 | 144/150 | 10.0 [-13.3, 33.3] | 0.5811 |
| MB-VLGC automatic | 30/30 | 30/30 | 30/30 | 140/150 | 0.0 [0.0, 0.0] | 1 |
| VLGC (original) | 2/30 | 5/30 | 5/30 | 150/150 | -10.0 [-23.3, 0.0] | 0.25 |
| GC | 0/30 | 8/30 | 8/30 | 150/150 | -26.7 [-43.3, -13.3] | 0.007812 |
| TE | 13/30 | 16/30 | 16/30 | 80/150 | -10.0 [-26.7, 6.7] | 0.4531 |
| VLTE | 16/30 | 18/30 | 18/30 | 95/150 | -6.7 [-20.0, 6.7] | 0.625 |
| PCMCI+ | 5/30 | 0/30 | 19/30 | 121/150 | 16.7 [3.3, 30.0] | 0.0625 |
| GG-BC | 30/30 | 30/30 | 30/30 | 142/150 | 0.0 [0.0, 0.0] | 1 |

## Paired comparisons of the MB-VLGC variants and GG-BC

Differences are A minus B in percentage points. Intervals use 50,000 paired, class-stratified percentile resamples with a fixed seed. McNemar tests are two-sided and exact. The pooled test compares correctness, and subgroup tests compare correctness within positives or controls. P-values and intervals are pointwise. When paired outcomes are identical, the empirical interval may collapse to zero. [Paired results](paired_comparisons.csv) contain subgroup tests and the matched near-fixed comparisons.

| A | B | Sensitivity | Specificity | Accuracy | Binary F1 | Class-macro F1 | A-only, B-only correct | Exact p |
|---|---|---|---|---|---|---|---|---|
| MB-VLGC old order | MB-VLGC automatic | -23.3 [-40.0, -10.0] | 33.3 [22.7, 44.0] | 23.9 [14.4, 33.3] | 7.4 [-1.8, 16.3] | 17.5 [8.7, 26.3] | 68, 25 | 9.376e-06 |
| MB-VLGC old order | GG-BC | -23.3 [-40.0, -10.0] | -27.3 [-36.0, -18.7] | -26.7 [-34.4, -18.9] | -43.1 [-54.5, -31.6] | -31.1 [-39.4, -22.7] | 8, 56 | 5.563e-10 |
| MB-VLGC automatic | GG-BC | 0.0 [0.0, 0.0] | -60.7 [-68.7, -52.0] | -50.6 [-57.2, -43.3] | -50.5 [-57.8, -43.1] | -48.5 [-55.6, -41.6] | 2, 93 | 2.303e-25 |

| A | B | Scope | Both scored | A-only, B-only correct | Exact p |
|---|---|---|---|---|---|
| MB-VLGC old order | MB-VLGC automatic | positives | 30 | 0, 7 | 0.01562 |
| MB-VLGC old order | MB-VLGC automatic | controls | 150 | 68, 18 | 5.294e-08 |
| MB-VLGC old order | GG-BC | positives | 30 | 0, 7 | 0.01562 |
| MB-VLGC old order | GG-BC | controls | 150 | 8, 49 | 2.717e-08 |
| MB-VLGC automatic | GG-BC | positives | 30 | 0, 0 | 1 |
| MB-VLGC automatic | GG-BC | controls | 150 | 2, 93 | 2.303e-25 |

## Generator validity and spectral effects

The sustained cases average 30.50% non-base delay per carrier (30.45–30.56%) compared with 0.79% in the near-fixed cases and 30.50% in the frozen single-component cases. The source index moves backward at each hold entry, as in the single-component mechanism, and resumes its baseline mapping at exit. The two holds are staggered across carriers and can overlap. Each valid source is a prior sample in the available record. Early samples with no source from a particular carrier retain that carrier's frozen zero contribution.

The new maximum delays are 104–401 samples, covered by the configured H range of 106–407 on the same cases. The horizon is ceil(0.205N) and remains within the notebook's floor(N/4) cap. The broader nominal horizon applies to MB-VLGC, original VLGC, VLTE, analytical GG-BC and the fit and decision ranges for PCMCI+. GC retains its native automatic CCF horizon ceil(0.20N); TE keeps its no-cap interface. The [protocol](protocol.md) documents each change.

Whole-record one-sided FFT power fractions include DC and use the effective band cutoffs of 1.25–20, 20–60 and 60–100 Hz. The 10/40/80 Hz target carriers retain 70.8%, 69.7% and 70.9% in their own bands, versus 99.6%, 99.1% and 98.9% near fixed. Outside-band power in the observed Y mixture increases from 2.5% to 23.3%, including an increase in DC from 0.02% to 3.88%. The underlying X mixture is identical between the regimes. The strongest non-DC peak stays within 1 Hz of the carrier in 28/30, 27/30 and 29/30 sustained cases, respectively. The remaining peaks shift into the sub-Hz range. The filter outputs can contain signal from other carriers. [Per-case spectra](spectra.csv), [power allocation figure](figures/spectral_allocation.pdf), [case 001 spectra](figures/spectra_case_001.pdf).

## Regression orders, band detections and lag trajectories

The old inclusive variant uses the pre-correction regression-order rule. The automatic variant selects order by the raw signed R-style CCF peak, floored at one. The variants have identical hybrid and raw DTW paths. A negative alignment anchor skips DTW, and a nonnegative anchor is the actual inclusive DTW bound. The configured H covers generated delays. DTW ran on 52 of 90 sustained band fits per variant. Among fits with DTW, each band's mean proportion of non-base samples inside the actual window was only 7.7–22.5%. A band detection below is the notebook's F-test-or-BIC flag. Fisher aggregation uses the p-values for the pooled MB-VLGC decision.

| Panel | MB order rule | Band | Band detections | Order min / median / max | Signed CCF anchor range | DTW fits; bound range |
|---|---|---|---|---|---|---|
| control | MB-VLGC automatic | 10hz | 63/150 | 1 / 1 / 337 | -386 to 394 | 71; 0 to 394 |
| control | MB-VLGC automatic | 40hz | 39/150 | 1 / 1 / 314 | -371 to 350 | 77; 4 to 350 |
| control | MB-VLGC automatic | 80hz | 45/150 | 1 / 1 / 381 | -387 to 381 | 75; 5 to 381 |
| control | MB-VLGC old order | 10hz | 41/150 | 103 / 254 / 409 | -386 to 394 | 71; 0 to 394 |
| control | MB-VLGC old order | 40hz | 10/150 | 103 / 254 / 409 | -371 to 350 | 77; 4 to 350 |
| control | MB-VLGC old order | 80hz | 14/150 | 103 / 254 / 409 | -387 to 381 | 75; 5 to 381 |
| sustained | MB-VLGC automatic | 10hz | 25/30 | 1 / 2 / 15 | -123 to 352 | 13; 2 to 352 |
| sustained | MB-VLGC automatic | 40hz | 16/30 | 1 / 8 / 83 | -142 to 233 | 23; 5 to 233 |
| sustained | MB-VLGC automatic | 80hz | 28/30 | 1 / 4 / 134 | -146 to 368 | 16; 4 to 368 |
| sustained | MB-VLGC old order | 10hz | 18/30 | 106 / 250 / 407 | -123 to 352 | 13; 2 to 352 |
| sustained | MB-VLGC old order | 40hz | 7/30 | 106 / 250 / 407 | -142 to 233 | 23; 5 to 233 |
| sustained | MB-VLGC old order | 80hz | 7/30 | 106 / 250 / 407 | -146 to 368 | 16; 4 to 368 |

[Band-level fits](mb_band_fits.csv) include nominal and effective search bounds, actual orders, anchors and results. [Baseline diagnostics](baseline_diagnostics.csv) summarize selected VLGC, GC and GG-BC orders and TE/VLTE embeddings, and the [individual predictions](predictions.csv) include PCMCI+ detected lags. TE and PCMCI+ have no selected VAR-style regression order. Analytical GG-BC does not estimate a time-varying lag path.

| Panel | Band | Cases | DTW available | Non-base truth within bound, mean among DTW fits | Median case hybrid MAE | Median case effective first-regressor MAE |
|---|---|---|---|---|---|---|
| near_matched | 10hz | 30 | 13 | 46.2% | 55.5 | 18.0 |
| near_matched | 40hz | 30 | 22 | 81.8% | 30.4 | 15.8 |
| near_matched | 80hz | 30 | 18 | 88.9% | 67.4 | 13.2 |
| sustained | 10hz | 30 | 13 | 7.7% | 180.4 | 149.4 |
| sustained | 40hz | 30 | 23 | 13.8% | 160.8 | 139.7 |
| sustained | 80hz | 30 | 16 | 22.5% | 174.8 | 148.1 |

These errors compare each filtered-band path to the nominal carrier's truth. Cross-carrier leakage and sinusoidal phase ambiguity limit that interpretation. The hybrid output for a skipped negative-anchor fit contains the signed CCF anchor as a placeholder. Its MAE describes that output, while the effective trajectory reflects contemporaneous unwarped X at the first regressor. The order rules can retain different initial observations. The plots show the current variant's effective path. [Lag error table](lag_errors.csv), [representative plots](figures/), [raw, hybrid and effective arrays](mb_paths/), [original R alignment arrays](r_paths/).

## Reproducibility

[Inputs and hashes](inputs.csv), [frozen source manifest](source_hashes.sha256), [pre-run freeze](pre_evaluation.sha256), [coverage and failures](failures.csv), [analytical frequency tests](bc_frequencies/), and [execution instructions](README.md). Bootstrap GG was excluded. The paired confidence intervals use resampling of saved predictions.
