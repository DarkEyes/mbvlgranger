# Proposed replacement for ICDM §5.3, Table 4

**Table 4. Recovery of known frequency-specific delays by the frozen MB-VLGC hybrid alignment.** Thirty multifrequency realizations were sampled at 250 Hz. The frozen alignment searches signed CCF lags up to 25 samples in effective bands of 1.25–20, 20–60 and 60–100 Hz. All lags and MAEs are in samples.

| Carrier | True lag | Realizations | n | Mean representative lag | Signed bias | Representative MAE [95% CI] | Pointwise MAE [95% CI] | Within ±1 / ±2 | Coverage |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 Hz | 15 | All | 30 | −6.63 | −21.63 | 21.63 [16.47, 26.80] | 22.32 [17.43, 27.21] | 20% / 20% | 98.9% |
| 10 Hz | 15 | Significant | 24 | −9.58 | −24.58 | 24.58 [19.25, 29.88] | 24.85 [19.69, 30.00] | 13% / 13% | 98.7% |
| 40 Hz | 8 | All | 30 | −3.03 | −11.03 | 11.43 [7.07, 15.80] | 11.66 [7.33, 15.97] | 40% / 40% | 99.3% |
| 40 Hz | 8 | Significant | 29 | −3.41 | −11.41 | 11.83 [7.41, 16.34] | 12.05 [7.73, 16.48] | 38% / 38% | 99.3% |
| 80 Hz | 4 | All | 30 | −4.13 | −8.13 | 11.13 [7.33, 15.00] | 10.98 [7.22, 14.83] | 43% / 43% | 99.3% |
| 80 Hz | 4 | Significant | 28 | −5.54 | −9.54 | 11.11 [6.93, 15.18] | 11.15 [7.04, 15.20] | 46% / 46% | 99.3% |

The representative lag is each realization's median estimated delay over targets with observed true and estimated source indices. Signed bias is the mean representative lag minus truth. Representative MAE averages absolute errors of the realization medians. Pointwise MAE averages absolute delay error within each trajectory, then averages the realization means. Coverage is the percentage of targets with observed true source for which an estimate points to an observed source, averaged over realizations. All target-overlap calculations retain valid zero and negative delays. Significance is a band-by-realization decision using F-test p ≤ .05 or BIC improvement ratio ≥ .5. Confidence intervals are pointwise 95% percentile bootstraps with the realization as the resampling unit. [Source metrics](results/summary.csv)

## Suggested §5.3 results text

> We assessed frequency-specific delay estimation on 30 fixed-delay realizations sampled at 250 Hz. The selected hybrid alignment had pointwise mean absolute errors of 22.32, 11.66 and 10.98 samples at 10, 40 and 80 Hz, respectively, against inserted delays of 15, 8 and 4 samples. The hybrid underestimated the realization-level median delay in aggregate in all three bands. It recovered the strict three-band ordering in 4 of 30 realizations. Conditioning on significant band detections did not consistently improve lag accuracy.
>
> In the prespecified factorial comparison, signed CCF search was the largest contributor to the deterioration from the June settings. When the strongest absolute correlation occurred at a negative lag, the implementation reported that signed alignment and bypassed DTW. Most negative anchors were close to periodic aliases. Retaining the frozen bands and horizon while restricting the alignment to nonnegative lags reduced common-interval pointwise MAE to 7.58, 2.03 and 3.41 samples. With the historical narrow bands and 20-sample horizon, the same implementation attained 1.80, 1.17 and 1.52 samples and recovered the three-band order in 21 of 30 realizations. This restricted result supports characteristic delay estimation when causal direction is independently established and the bands are prespecified. The signed-search results provide limited support for unrestricted delay estimation on these periodic signals. The separate variable-delay experiment retained 12.99–14.91 samples of raw-path error on feasible plateaus, which limits claims about tracking changing delays.

Place the full factorial, CCF and raw DTW comparisons in the supplement. Of the frozen cases, 12/30 at 10 Hz and 17/30 each at 40 and 80 Hz had raw paths. Report raw-path errors with those denominators and compare methods on paired support. The replacement table uses the verified frozen cohort. The numerical provenance of the May ICDM table remains unresolved.
