# MB-VLGC restricted-search sensitivity

**Keep signed search as the primary causal detection configuration.** Changing only `allow_neg_lag` produced **121 additional false positives among 150 independent controls**, with no additional true positives. The previously verified lag-accuracy gain still supports nonnegative search as a separate alignment analysis when the direction is established independently. A positive-only search does not establish that direction, and the regression can still use contemporaneous X.

## Detection on the frozen 300 cases

Each of the five causal regimes had 30/30 detections in both modes. Independent-control accuracy fell from **140/150 (93.3%) to 19/150 (12.7%)**. All 121 discordant predictions were new false positives, with zero reversals. The false-positive rate rose by **80.67 percentage points** (paired 95% CI **74.00 to 86.67 points**, exact two-sided McNemar **p = 7.52 × 10⁻³⁷**). Overall accuracy fell by **40.33 points** (95% CI **−43.33 to −37.00**). The pooled multifrequency panel contains the 60 fixed and variable multifrequency positives and the same 150 controls from the manuscript comparison. [Per-regime metrics](results/detection_metrics.csv) · [Prediction changes](results/disagreements.csv) · [Paired intervals](results/paired_detection_intervals.csv)

| Benchmark panel | Search | TP / TN / FP / FN | Accuracy | Sensitivity | Specificity | Precision | Binary F1 | Macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| All 300 | Signed | 150 / 140 / 10 / 0 | 96.67% | 100% | 93.33% | 93.75% | 0.968 | 0.967 |
| All 300 | Nonnegative | 150 / 19 / 131 / 0 | 56.33% | 100% | 12.67% | 53.38% | 0.696 | 0.461 |
| Pooled multifrequency | Signed | 60 / 140 / 10 / 0 | 95.24% | 100% | 93.33% | 85.71% | 0.923 | 0.944 |
| Pooled multifrequency | Nonnegative | 60 / 19 / 131 / 0 | 37.62% | 100% | 12.67% | 31.41% | 0.478 | 0.351 |

Band-level significance increased at 10 Hz from 24/30 to 27/30 in the fixed cohort and from 25/30 to 27/30 in the variable cohort. The 40 and 80 Hz calls stayed identical in both. The independent controls use the unfiltered route. Their F-test-or-BIC counts increased from 78/150 to 150/150, while the actual broadband BIC decision increased from 10/150 to 131/150. Both routes received the restriction. Fit order was identical across modes in every one of the 450 paired fits. [Band decisions](results/band_significant_counts.csv) · [Fit settings and timing](results/band_fits_and_timing.csv)

Of the 121 newly positive controls, **62** had a signed negative anchor that bypassed DTW, and **59** already had a nonnegative CCF anchor that stayed unchanged. The latter switch from signed-window DTW to forward-only DTW. Their mean BIC improvement rose from 0.414 to 0.660, crossing the frozen threshold of 0.50. The false-positive increase therefore extends beyond enabling DTW on cases that previously bypassed it. The alignment is chosen using the observed Y, which can increase in-sample predictive fit even when the two original series are independent. [Control breakdown](results/controls_branch_diagnostics.csv)

## Effective predictor timing

Across 549,103 fitted rows per mode, the first X term used **X(t)** in 44.10% of rows with signed search and 5.40% with restricted search. At least one row used contemporaneous X in 427/450 and 419/450 fits, respectively. In the controls alone, the corresponding fitted-row fractions were 61.01% and 8.29%. No fitted source index was later than its target in either mode. For banded fits, these timestamps refer to the zero-phase-filtered series. Forward–backward filtering still uses observations on both sides of a time point.

In the signed negative-anchor branch, unwarped X is advanced one row before the lagged design is built, so the first term uses X(t). Under either search mode, a positive mean alignment with a selected zero at an individual target can also supply X(t). The sensitivity run used the existing predictor preparation. The prior fixed-delay results, reused for the exact frozen-band restricted setting, improved shared-interval pointwise MAE from 22.31 / 11.64 / 10.98 to 7.58 / 2.03 / 3.41 samples at 10 / 40 / 80 Hz. These timing gains do not imply valid detection inference under the restricted run. [Timing counts](results/timing_summary.csv)

## Historical unrestricted lag discrepancy

The June 3 implementation reproduced **all 90 archived integer lags and all 90 band significance outcomes** at its actual settings. The current implementation on those same settings returned identical CCF vectors, anchors and bypass decisions. Increasing the signed DTW library window from `a` to `a+1` lowered common-interval pointwise MAE by **0.04, 1.29 and 0.48 samples**. The regression-order correction changed significance counts from **20/16/24** to **26/28/28**, while leaving raw and hybrid trajectories identical at a fixed window setting. Reverting both corrections in the current definitions reproduced the original trajectories and fit statistics.

| Carrier | June 3 pointwise MAE | Current, June 3 settings | Current frozen bands, H = 20 | Current frozen bands, H = 25 |
|---|---:|---:|---:|---:|
| 10 Hz | 12.84 | 12.80 | 13.41 | 22.31 |
| 40 Hz | 9.58 | 8.29 | 11.54 | 11.64 |
| 80 Hz | 5.34 | 4.86 | 4.30 | 10.98 |

The configuration bridge uses the same 30 records and fixed target interval at each step. The horizon change explains most of the 10 and 80 Hz gap on that bridge. The change of band plan explains the largest increase at 40 Hz. Reporting also matters. June's all-case legacy integer MAEs were **13.20 / 9.70 / 5.00**. Restricting the error to significant positive estimates gave **10.69 / 3.14 / 2.74**, based on 13, 7 and 19 records. At 40 Hz, significance alone gave a 15.06-sample MAE before positivity excluded nine of the sixteen significant records. The numerical legacy errors therefore measure different subsets than complete-cohort hybrid accuracy. [Historical matched estimates and SDs](historical_provenance.md) · [Paired configuration bridge](results/history_bridge_summary.csv)

## Original real-world notebook cases

The local Old Faithful, Gas Furnace, and FC5/FC3 EEG files and their literal notebook settings were available. Current signed and restricted overall calls agreed on all three. Old Faithful and EEG were positive in both, and Gas Furnace was negative in both. EEG's significant bands increased from three to five. The historical notebook snapshots failed full band-statistic parity against their stored displays, and the local Old Faithful input has 272 observations while the manuscript states 298. Treat these as sensitivity checks on the documented local executions. The Chicken–Egg cell reads the right CSV but calls MB-VLGC on unrelated session variables `x` and `y`, so its original MB-VLGC input is unverified. [Real-case outputs and source audit](results/real_case_provenance.csv)

## November Table 5

The whole experiment remains **unresolved**. Every entry labeled **Unrestricted** exactly matches the quartiles of the verified June 4 **nonnegative** search on its significant detections. Applying a positivity gate to that run gives the same quartiles because every significant lag was positive. The artifacts do not establish who copied the values into November or how the other column was generated. [Provenance audit](historical_provenance.md)
