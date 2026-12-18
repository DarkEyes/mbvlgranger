# Lag recovery findings

MB-VLGC recovered fixed broadband delays and reduced full-record errors at 40 and 80 Hz relative to the same notebook estimator run broadband. Its advantage nearly disappeared during multifrequency holds. The 10 Hz delays and the large scaled single-source holds were poorly recovered. Bandwise estimates reduced the magnitude of between-band delay errors relative to cross-correlation, while often getting the order of the delays wrong.

## Frozen benchmark

Each row pools 30 datasets over eligible targets. Error is in samples. MB-VLGC and both broadband VLGC columns score the first X regressor. The table uses each estimator's available support.

| Regime | Band | MB-VLGC MAE | MB-VLGC RMSE | MB-VLGC coverage | Notebook broadband MAE | Native R broadband MAE | Global CCF MAE | Sliding CCF MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Basic fixed | Unfiltered | 0.22 | 1.52 | 100.0% | 0.22 | 47.21 | 0.00 | 0.00 |
| Broadband fixed | 1–80 Hz | 0.88 | 2.07 | 100.0% | 0.98 | 86.16 | 0.18 | 0.64 |
| Broadband fixed | 81–118.75 Hz effective | 3.51 | 4.88 | 99.9% | 0.98 | 86.16 | 2.40 | 8.82 |
| Multifrequency fixed | 10 Hz | 11.80 | 13.07 | 100.0% | 10.38 | 73.95 | 20.19 | 17.92 |
| Multifrequency fixed | 40 Hz | 4.26 | 5.68 | 100.0% | 7.96 | 74.55 | 10.81 | 13.34 |
| Multifrequency fixed | 80 Hz | 2.82 | 4.18 | 99.9% | 6.83 | 75.05 | 11.16 | 12.88 |
| Multifrequency variable | 10 Hz | 11.78 | 13.04 | 100.0% | 10.29 | 78.68 | 19.17 | 17.94 |
| Multifrequency variable | 40 Hz | 4.32 | 5.74 | 100.0% | 7.76 | 79.85 | 10.39 | 13.19 |
| Multifrequency variable | 80 Hz | 3.08 | 4.36 | 99.9% | 6.61 | 80.68 | 12.17 | 12.89 |
| Scaled single-source variable | Unfiltered | 88.63 | 181.25 | 100.0% | 88.63 | 60.31 | 84.49 | 25.89 |

### Inside generator holds

| Regime | Band | Eligible points | MB-VLGC MAE | MB-VLGC RMSE | MB-VLGC coverage | Notebook broadband MAE | Native R broadband MAE | Global CCF MAE | Sliding CCF MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multifrequency variable | 10 Hz | 200 | 15.60 | 16.92 | 100.0% | 12.58 | 67.72 | 25.15 | 18.61 |
| Multifrequency variable | 40 Hz | 290 | 10.31 | 11.61 | 100.0% | 10.23 | 74.74 | 15.49 | 18.34 |
| Multifrequency variable | 80 Hz | 337 | 8.46 | 9.94 | 100.0% | 8.18 | 99.62 | 15.13 | 16.85 |
| Scaled single-source variable | Unfiltered | 12,230 | 283.14 | 324.05 | 100.0% | 283.14 | 184.79 | 270.08 | 255.28 |

Restricting the multifrequency holds to points whose true delay actually departs from base gives MB-VLGC MAEs of **16.21, 10.92 and 8.96** samples at 10, 40 and 80 Hz. The first point of each multifrequency hold is at its base delay.

Sliding CCF covered **24.5%** of scaled single-source hold targets. Centered windows fully inside an exact constant hold have no target variance. On the 3,000 held targets shared by all methods, MAE was 246.03 for MB-VLGC, 156.50 for native R VLGC, 236.67 for global CCF and 255.28 for sliding CCF. The full MAE, RMSE and coverage for every band, stage, scope and comparator are in [metrics.csv](metrics.csv).

### Why recovery degrades

- **The realized DTW window constrains hold recovery.** Every scaled single-source hold target (12,230 of 12,230) exceeded its case's realized MB-VLGC DTW bound. About half (6,184) also exceeded the nominal search horizon. The generator jumps backward in source index at hold entry, while the raw DTW source path is monotonic. At 40 Hz, 156 of 290 multifrequency hold targets exceeded the realized bound of the runs with a raw path, and 11 of 30 runs skipped DTW after a negative CCF peak. At 80 Hz the corresponding figures were 143 of 337 targets and 14 of 30 runs.
- **Periodic ambiguity affects the CCF anchor.** A 10 Hz carrier has a period of 25 samples. The observed anchor of −10 is one full period away from the true fixed lag of +15, and the absolute-correlation objective admits half-cycle ambiguities as well. Negative CCF peaks skipped DTW in 18 of 30 fixed and 17 of 30 variable multifrequency runs at 10 Hz. During 10 Hz holds, raw DTW had 37% coverage, the signed selected trace had MAE 26.18, and the effective first-regressor trace had MAE 15.60. Part of the apparent reduction comes from replacing a negative candidate with a current-sample X regressor via the notebook branch. [Per-case diagnostics](diagnostics.csv)
- **Bandwise accuracy and band ordering differ.** In multifrequency variable cases, the three pairwise lag differences had effective MAEs of 5.23–11.06 samples for MB-VLGC, 13.80–19.62 for global CCF and 15.69–18.28 for sliding CCF on their respective supports. MB-VLGC ordered the pairs correctly on 29–49% of unequal-delay points, versus 41–70% for global CCF and 44–52% for sliding CCF. Either broadband trajectory supplies the same delay to both bands, so it has zero ordering accuracy when the true delays differ. [Band contrasts](band_contrasts.csv)
- **Native R trajectories have a known positional-indexing issue.** The installed routine subtracts the X index at the t-th path entry from t even when that entry refers to a different Y index. This can produce selected delays beyond the CCF or DTW horizon. Its negative-peak branch has no effective source, which reduced its coverage to roughly 60–66% across the multifrequency bands. Its original behavior is retained in the metrics and trajectory exports. [Alignment audit source](references/native_vlgc_source.txt)

## Supplementary repeated-hold experiment

| Share of targets at non-base delay | 0% | 19% | 38% | 57% | 76% | 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MB-VLGC overall MAE | 0.01 | 2.24 | 4.48 | 6.73 | 9.32 | 14.07 |
| MB-VLGC held MAE | — | 11.48 | 11.54 | 11.55 | 11.58 | 14.07 |
| MB-VLGC held RMSE | — | 12.97 | 13.04 | 13.08 | 13.36 | 16.13 |
| MB-VLGC held coverage | — | 100.0% | 100.0% | 100.0% | 99.8% | 97.8% |
| Global CCF held MAE | — | 9.50 | 9.50 | 9.50 | 11.16 | 23.81 |
| Sliding CCF held MAE | — | 9.50 | 11.04 | 13.94 | 16.99 | 20.82 |

The median MB-VLGC CCF anchor stayed at the five-sample base lag through 76% non-base share. At 19–57%, 95% of eligible held targets exceeded that bound in each condition. At 95%, raw DTW coverage fell to 66.7%, and MB-VLGC had the lowest available-case held MAE among the evaluated methods. The 30 source realizations are repeated across conditions. This supplementary result measures repeated short holds with target noise throughout, whereas the scaled single-source benchmark has one long exact hold.

## Representative trajectories

[Basic fixed](plots/frozen_basic.png) · [Broadband fixed](plots/frozen_broadband.png) · [Scaled variable](plots/frozen_variable.png) · [Multifrequency fixed](plots/frozen_multifreq.png) · [Multifrequency variable](plots/frozen_multifreq_variable.png) · [Multifrequency hold detail](plots/frozen_multifreq_variable_holds.png) · [Gaussian proportion](plots/proportion_gaussian.png) · [AR(1) proportion](plots/proportion_ar1.png)

The main overlays use the corrected notebook broadband comparator to keep carrier-scale differences readable. Native R traces are available in the point-level outputs and are included in the numerical comparison.
