# CAMELS-US case study findings

The frozen sample contains 30 catchments, 10 in each BFI tertile, across 13 HUC2 regions. All rates below use the full cohort unless a different denominator is given. Native MB-VLGC and broadband decisions are nominal algorithmic outputs after adaptive alignment.

## Detection

- **P1 met.** Forward MB-VLGC detected 30/30 (100.0%) with 30/30 completed fits. The prespecified target was 70%.
- **P2 missed.** Reverse MB-VLGC gave 30 positive and 0 negative decisions, with 0 failures. The failure bounds were 100.0%–100.0% across 30 catchments against the 10% ceiling.
- Reverse predictability is a diagnostic for retrospective analysis. Shared drivers, persistence, filtering and target-adaptive alignment can contribute to it.
- **P5a met.** MB-VLGC's forward detection advantage was +6.7 percentage points against the +5-point target. MB-VLGC alone gave 2 positives and broadband alone gave 0, with 30/30 paired completions.

### Supplementary benchmark-consistent decisions

- **P1 met.** Fisher MB-VLGC gave 30/30 forward positives. The legacy BIC-ratio comparison gave 1/30 broadband positives.
- **P2 missed.** Fisher MB-VLGC reverse gave 30 positives, 0 successful negatives and 0 failures. The failure bounds were 100.0%–100.0%.
- **P5a met.** The supplementary forward detection advantage was +96.7 percentage points, with 30/30 paired completions.

### GG spectral evidence

- GG P_to_Q, broadband: 26/30 usable native Bonferroni-option positive and 30/30 pointwise positive, with spectra for 30/30.
- GG P_to_Q, high: 25/30 usable native Bonferroni-option positive and 29/30 pointwise positive, with spectra for 30/30.
- GG P_to_Q, low: 23/30 usable native Bonferroni-option positive and 30/30 pointwise positive, with spectra for 30/30.
- GG Q_to_P, broadband: 17/30 usable native Bonferroni-option positive and 25/30 pointwise positive, with spectra for 30/30.
- GG Q_to_P, high: 16/30 usable native Bonferroni-option positive and 24/30 pointwise positive, with spectra for 30/30.
- GG Q_to_P, low: 15/30 usable native Bonferroni-option positive and 20/30 pointwise positive, with spectra for 30/30.

## Temporal characterization

- **P3 met.** The hybrid low-minus-high alignment was at least one day in 27/30 (90.0%), with 30/30 complete pairs and 1 ordered pairs involving a negative alignment. CCF ordered 30/30 with 30/30 complete pairs.
- **P3 shared met.** The hybrid low-minus-high alignment was at least one day in 27/30 (90.0%), with 30/30 complete pairs and 1 ordered pairs involving a negative alignment. CCF ordered 30/30 with 30/30 complete pairs.
- **P4 exploratory.** Spearman rho was 0.433 against the original 0.20 target, using 30/30 BFI and low-band alignment pairs.
- Broadband median characteristic alignment was 0.00 days, with median within-basin IQR 0.00 days. 0/30 eligible anchors hit the search boundary and 0/30 used the negative-anchor fallback.
- High median characteristic alignment was 0.00 days, with median within-basin IQR 0.00 days. 0/30 eligible anchors hit the search boundary and 1/30 used the negative-anchor fallback.
- Low median characteristic alignment was 2.06 days, with median within-basin IQR 3.00 days. 0/30 eligible anchors hit the search boundary and 0/30 used the negative-anchor fallback.

## P5b. Added temporal information

Primary ordering agreed positively between CCF and the hybrid in 27/30 basins. The two low-minus-high contrasts differed by at least one day in 17/30 paired comparisons. Competing CCF peaks occurred in 0/60 primary forward band curves.

The hybrid trajectories and regression-offset arrays show the selected alignment's dispersion and the source dates used by the regression. The figures show the three prespecified gauges. Short-timescale rainfall–flow responses and slower storage dynamics provide a physical basis for examining the timescale contrast. Both the common-support CCF and the hybrid depend on the same daily inputs, and a statistical alignment can reflect shared subannual forcing or filter effects. [Carey et al. 2013](https://doi.org/10.1002/wrcr.20469) · [Zabaleta and Antigüedad 2013](https://doi.org/10.5194/hess-17-211-2013) · [Kirchner 2009](https://doi.org/10.1029/2008WR006912)

### Interpretation of the timing evidence

The shared-horizon analysis returned the same characteristic alignment in both bands for all 30 forward cases. Neither the MB anchors nor the conventional CCF peaked at the search cap in the primary analysis. The delay ordering therefore persisted when both searches had the same bound. The only primary pairs below the one-day threshold were Cub Creek at Phenix (02065500), the Biloxi River at Wortham (02481000), and Tymochtee Creek at Crawford (04196800). Their hybrid contrasts were 0.65, 0.62, and 0.53 days, respectively. The CCF contrast was one day in each.

The median forward contrast was 1.95 days for the hybrid and 3 days for CCF. CCF showed the ordering in all 30 gauges, with no competing peaks under the prespecified rule. The hybrid reduced the CCF contrast in all 30 gauges and reached the one-day threshold in 27. The band decomposition adds timing information beyond the broadband scalar. The hybrid adds a time-resolved description of the mapping, especially in the low band, where all 30 forward trajectories had nonzero IQR. These data do not independently establish that variation in the hybrid alignment tracks hydrologic response times. P5b supports describing a band-specific timing contrast and the dispersion of the fitted mapping. Evidence of an independently validated hybrid timing advantage over conventional CCF is limited.

The two examples at Sycamore Creek and Bull Creek had a zero-day high-band mean and low-band means of 2.06 and 2.86 days. Their CCF peaks already indicated longer low-band timing at 3 and 4 days, respectively. Cub Creek illustrates a less distinct separation even though its CCF peaks are ordered. Across the cohort, forward low-band alignment was positively associated with BFI. Both quantities use discharge, and storage, recession, antecedent wetness and common subannual drivers can contribute to the association. Broadband had a median forward alignment of zero days and obscured these differences between scales.

Reverse low-band fits used the negative-anchor fallback in all 30 gauges. In these fits the first discharge predictor used a contemporaneous observation on every regression row. This mechanism, along with zero-phase filtering and serial dependence, helps explain why the nominal reverse decisions cannot be treated as a physical causal test. The supplementary forward advantage is especially sensitive to the definition of a broadband positive: the legacy BIC-ratio flag marked 1 of 30 forward broadband fits and the primary enhanced rule marked 28 of 30.

### GG implementation audit

The run passed the frozen arguments directly to the installed native `grangers` 0.1.0 estimator and significance routine. In their automatically selected `p=0` branch, a positional `type.chosen` argument occupies `vars::VAR`'s order slot. `lag.max` initiates order selection and `VAR` uses its default intercept. The effective VAR type was therefore `const` despite the supplied `type="none"` recorded in the protocol. The archive records the effective observed SC order from the same order-selection procedure. It retains the explicit no-intercept order originally logged by the wrapper in a separate audit column. The package's native spectra, bootstrap significance and thresholds were retained as returned.

GG band summaries use exact integer Fourier-bin membership at the frozen closed band edges. This resolves roundoff at frequencies equal to a band boundary. The per-band table retains the original floating-point band count for audit. The package's per-frequency significance flags are unchanged.
