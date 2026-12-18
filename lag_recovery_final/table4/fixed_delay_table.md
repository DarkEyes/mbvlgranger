# Table 4. Fixed frequency-specific delay recovery

| Cohort | Carrier | True lag | n | Estimated lag [95% CI] | Bias [95% CI] | Representative MAE [95% CI] | Trajectory MAE [95% CI] | Within 1 / 2 | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 10 Hz | 15 | 30 | -6.63 [-11.80, -1.47] | -21.63 [-26.80, -16.47] | 21.63 [16.47, 26.80] | 22.32 [17.43, 27.21] | 20.0% / 20.0% | 98.9% |
| All | 40 Hz | 8 | 30 | -3.03 [-7.50, 1.43] | -11.03 [-15.50, -6.57] | 11.43 [7.07, 15.80] | 11.66 [7.33, 15.97] | 40.0% / 40.0% | 99.3% |
| All | 80 Hz | 4 | 30 | -4.13 [-8.97, 0.57] | -8.13 [-12.97, -3.43] | 11.13 [7.33, 15.00] | 10.98 [7.22, 14.83] | 43.3% / 43.3% | 99.3% |
| Significant | 10 Hz | 15 | 24 | -9.58 [-14.88, -4.25] | -24.58 [-29.88, -19.25] | 24.58 [19.25, 29.88] | 24.85 [19.69, 30.00] | 12.5% / 12.5% | 98.7% |
| Significant | 40 Hz | 8 | 29 | -3.41 [-8.10, 1.10] | -11.41 [-16.10, -6.90] | 11.83 [7.41, 16.34] | 12.05 [7.73, 16.48] | 37.9% / 37.9% | 99.3% |
| Significant | 80 Hz | 4 | 28 | -5.54 [-10.00, -0.89] | -9.54 [-14.00, -4.89] | 11.11 [6.93, 15.18] | 11.15 [7.04, 15.20] | 46.4% / 46.4% | 99.3% |

Lags and errors are in samples (4 ms/sample). Estimated lag is the mean of realization-level medians of the signed hybrid alignment output, including its signed CCF fallback. Bias is estimated minus true lag. Representative MAE is the mean absolute error of those medians. Trajectory MAE averages pointwise absolute errors within each realization, then across realizations. Coverage is the mean fraction of eligible targets with an in-record estimated source index. Each bracket gives a pointwise 95% realization-bootstrap CI. The significant subset uses the notebook's band rule (F-test p ≤ 0.05 or BIC ratio ≥ 0.5). Within 1 / 2 gives the percentages of realizations within one and two samples of truth.

### Raw latest-source DTW paths

| Cohort | Carrier | Paths / cohort | Estimated lag [95% CI] | Representative MAE [95% CI] | Trajectory MAE [95% CI] | Within 1 / 2, whole cohort |
|---|---:|---:|---:|---:|---:|---:|
| All | 10 Hz | 12/30 | -4.50 [-7.64, -1.18] | 19.50 [16.18, 22.64] | 18.91 [15.87, 21.89] | 0.0% / 0.0% |
| All | 40 Hz | 17/30 | 5.53 [3.50, 7.25] | 2.47 [0.75, 4.50] | 2.67 [1.12, 4.45] | 36.7% / 36.7% |
| All | 80 Hz | 17/30 | 3.82 [1.94, 5.72] | 1.59 [0.20, 3.47] | 2.73 [0.99, 4.79] | 46.7% / 50.0% |
| Significant | 10 Hz | 8/24 | -2.50 [-7.00, 2.00] | 17.50 [13.00, 22.00] | 17.73 [13.32, 22.08] | 0.0% / 0.0% |
| Significant | 40 Hz | 16/29 | 5.38 [3.25, 7.17] | 2.62 [0.83, 4.75] | 2.81 [1.20, 4.63] | 34.5% / 34.5% |
| Significant | 80 Hz | 15/28 | 3.80 [1.69, 6.00] | 1.67 [0.08, 3.78] | 2.09 [0.48, 4.21] | 42.9% / 46.4% |

Raw-path errors and estimated lags use available paths. A realization without a path contributes zero coverage and cannot count as within tolerance in the whole-cohort column. Every available path covered all eligible targets.
