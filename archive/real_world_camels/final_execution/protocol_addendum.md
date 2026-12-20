# CAMELS-US prespecified reporting addendum

**15 December 2026 Bangkok time · Frozen before CAMELS execution**

This addendum accompanies the frozen advisor protocol. The primary decisions, thresholds, data, cohort, estimators and settings in the protocol apply as written. The case study remains gated on Teddy confirming that he sent the protocol to Chai.

## Supplementary synthetic-benchmark decision rules

Apply two decision rules used by the frozen synthetic benchmark to statistics already produced by the CAMELS fits. Use both directions and both MB horizon settings. Broadband has one 45-day fit per direction. The two rules are from notebook cell 7, `vlf_granger` and `fishers_combined_test`, as exercised in `synthetic_revision/full_benchmark/run_python.py` and documented in its `config.json`.

- **MB-VLGC.** On the native high- and low-band nominal regression F-test p-values, compute Fisher's statistic −2 × [ln(p_high) + ln(p_low)] and the benchmark's combined value 1 − CDF of χ² with 4 degrees of freedom. A native p-value of zero yields an infinite statistic and a combined value of zero. A combined value of at most 0.05 gives a positive decision. The scored rule requires both successful CAMELS fits. Export a missing decision and both-band coverage if either is failed or unavailable.
- **Broadband VLGC.** Use the native legacy `XgCsY` flag, a BIC difference ratio of at least 0.50. Export a missing decision if the broadband fit failed or its statistic is unavailable.

Report per-gauge decisions and statistics beside the frozen primary flags, along with agreement, positives, successful negatives and failures by method and direction, and the supplementary paired forward rate difference. Use 30 as the denominator for full-cohort rates and report valid-fit coverage and disagreement counts among completed pairs. For the supplementary forward rate difference, a missing decision contributes zero positive credit, with missingness shown separately. Use the same P1, P2 and P5a targets for the supplementary descriptive comparison. Fisher values and decisions are nominal benchmark outputs. Timing estimates come from the existing hybrid trajectories. These summaries use existing fit statistics and require no additional fitting.

## P2 failure bounds

For reverse detection among 30 selected basins, let D be the count of positive decisions and F the count of failed or unavailable reverse decisions. Report D, the number of successful negative decisions, F, and the full-cohort identification interval [D/30, (D+F)/30]. The lower endpoint is the number of observed positives per selected catchment. Treat failure as unknown for reverse rejection.

- **Met** when the upper endpoint is at most 10%.
- **Missed** when the lower endpoint exceeds 10%.
- **Inconclusive** when the interval crosses the threshold, meaning D ≤ 3 < D+F.

Apply this reporting rule to the primary MB-VLGC P2 assessment and the supplementary benchmark-consistent MB-VLGC P2 assessment. Present equivalent failure bounds for all supplementary rate cells, with the named P2 threshold applied only to MB-VLGC.
