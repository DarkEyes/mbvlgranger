# A3 — Controlled multi-band search and aggregation sensitivity

17 December 2026 · Diagnostic results for author and coordinator review

On the 150 independent controls, changing from signed to nonnegative search added 52 false positives with Fisher and 51 with Bonferroni. Switching from Fisher to Bonferroni reduced the total by one with signed search and two with nonnegative search. Every configuration detected all 60 multi-frequency positives.

## Detection results

| Metric | Signed + Fisher | Nonnegative + Fisher | Signed + Bonferroni | Nonnegative + Bonferroni |
|---|---:|---:|---:|---:|
| Fixed multi-frequency recall | 100% (30/30) | 100% (30/30) | 100% (30/30) | 100% (30/30) |
| Variable multi-frequency recall | 100% (30/30) | 100% (30/30) | 100% (30/30) | 100% (30/30) |
| True positives | 60 | 60 | 60 | 60 |
| True negatives | 64 | 12 | 65 | 14 |
| False positives | 86 | 138 | 85 | 136 |
| False negatives | 0 | 0 | 0 | 0 |
| Specificity | 42.67% | 8.00% | 43.33% | 9.33% |
| False-positive rate | 57.33% | 92.00% | 56.67% | 90.67% |
| Accuracy | 59.05% | 34.29% | 59.52% | 35.24% |
| Macro-F1 | 59.03% | 30.66% | 59.50% | 31.97% |
| Coverage | 100% (210/210) | 100% (210/210) | 100% (210/210) | 100% (210/210) |
| Failed case decisions | 0 | 0 | 0 | 0 |
| Missing or invalid band results | 0/630 | 0/630 | 0/630 | 0/630 |

Specificity and false-positive rate use all 150 controls. Accuracy uses all 210 cases. Macro-F1 gives equal weight to the positive and negative classes. [Exact metric values](metrics.csv)

## Paired disagreements

Each row compares decisions on the same 150 controls. A case counted under “first only” or “second only” was called positive by that choice alone. All 60 positives agreed in all comparisons. The full export also includes comparisons where both factors change. [Paired counts](paired_disagreements.csv) · [Case IDs](disagreeing_cases.csv)

| First choice | Second choice | First only | Second only | Total disagreements |
|---|---|---:|---:|---:|
| Signed + Fisher | Nonnegative + Fisher | 2 | 54 | 56/150 |
| Signed + Bonferroni | Nonnegative + Bonferroni | 3 | 54 | 57/150 |
| Signed + Fisher | Signed + Bonferroni | 6 | 5 | 11/150 |
| Nonnegative + Fisher | Nonnegative + Bonferroni | 2 | 0 | 2/150 |

Even signed search rejected over half the independent controls with either aggregation rule under this decomposition. The observed false-positive rates describe this frozen benchmark. Bonferroni does not guarantee error control when the individual p-values are miscalibrated after data-dependent alignment. The usual Fisher chi-square reference assumes independent, calibrated null p-values. The adaptive horizon and noise-aware routing were off, and the alignment still depended on the observed signals.

## Configuration and verification

- All 210 frozen pairs used the requested bands 1–20, 20–60 and 60–100 Hz. At 250 Hz the effective bands were 1.25–20, 20–60 and 60–100 Hz. The frozen configuration used the default zero-phase Butterworth filter with prototype order 4 and second-order sections, a 25-sample horizon, inclusive DTW, automatic regression order, α = 0.05 and γ = 0.50. Adaptive horizons and noise-aware routing were off. Both search modes used the same signed cross-correlation rule for automatic regression order. [Configuration and source hashes](configuration.json)
- Before fitting controls, all 210 input files were matched against the frozen benchmark MD5 manifest and the SHA-256 hashes of the inputs in both archived bundles. All 360 positive case–search–band records were recovered. Signed rows came from the frozen synthetic benchmark. Nonnegative fixed-lag rows came from the matching `wide_25_nonnegative` factorial cell, and nonnegative variable-lag rows came from the sealed search-sensitivity run. The archived settings, band edges, fitted orders and nominal F-test p-values were checked. All 120 positive Fisher decisions and combined p-values matched their archived counterparts to numerical precision. [Input hashes](input_hashes.csv) · [Archived positive bands](archived_positive_bands.csv)
- The only new fits were 300 control dataset–mode evaluations, totaling 900 band fits. The filtered X and Y hashes and fitted orders matched across search modes for all 450 control–band pairs. All 1,260 band rows were usable and no band failed. Both aggregation methods reused each mode’s three nominal band-level F-test p-values exclusively. Fisher used the chi-square upper tail with six degrees of freedom. Bonferroni used `min(1, 3 × min(p-values))`. Both rejected at an aggregate p-value ≤ 0.05. [All band p-values](band_pvalues.csv) · [All 840 case decisions](case_decisions.csv) · [Band failures](band_failures.csv) · [Execution log](execution.log)

The accepted A1 and A2 results, approved A3 lag table, manuscript and estimator defaults were preserved. A before-and-after hash check covered 3,240 files in the existing benchmark, lag, manuscript and frozen-evidence trees and the authoritative notebook. [Verification log](verification.log)

## Reproduction

From the workspace root, replay scoring from the exported band fits with the pinned local environment. This performs zero model fits.

```sh
PYTHONDONTWRITEBYTECODE=1 venv/bin/python a3_multiband_sensitivity/summarize.py
```
