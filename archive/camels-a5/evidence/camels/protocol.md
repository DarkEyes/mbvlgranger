# CAMELS-US case study protocol

**Frozen 15 December 2026 Bangkok time · For Chai · Before CAMELS analysis**

This case study asks whether MB-VLGC provides interpretable frequency-specific alignment for daily precipitation and discharge. The detection predictions and timing predictions will be evaluated and reported separately. Teddy will send this frozen protocol to Chai before the first CAMELS model or CCF run. Execution will begin once Teddy confirms it was sent.

## Cohort and fixed examples

Select 30 gauges from the existing 274 eligible CAMELS-US catchments, ten from each BFI tertile. Sort the 274 by `baseflow_index` and gauge ID, and divide the ordered list into groups of 92, 91 and 91. With one NumPy PCG64 stream initialized to **15529996**, permute each group in increasing tertile order. Take the first gauge from each HUC2 encountered up to ten, then fill any remaining seats with the earliest unselected gauges in that same permutation. The low, middle and high tertiles cover 10, 10 and 8 HUC2 regions respectively. The full sample spans 13 distinct HUC2 regions. BFI is the CAMELS v2.0 estimated baseflow fraction.

Choose the selected basin nearest its full tertile BFI median, breaking ties by gauge ID. The three examples are **09510200 Sycamore Creek near Fort McDowell, Arizona**, **11476600 Bull Creek near Weott, California**, and **02065500 Cub Creek at Phenix, Virginia**. Plot all three regardless of results. Basin selection and figure designation use metadata only. The geographic and BFI design supports a diverse case series. Rates describe the 30 selected catchments.

| BFI tertile | Gauge IDs in BFI order |
| --- | --- |
| Low | 08066200, 05508805, **09510200**, 04196800, 06889500, 11148900, 02481000, 07060710, 07362100, 03285000 |
| Middle | 03237280, 06888500, 07291000, 05525500, 07261000, 02092500, 08066300, **11476600**, 14400000, 01644000 |
| High | 03173000, 01664000, 07066000, **02065500**, 03455500, 02465493, 08195000, 02111180, 12073500, 10259000 |

## Input and analysis support

Use the verified staged CAMELS-US v1.2 basin-mean Daymet precipitation (mm/day) and USGS daily mean discharge (ft³/s) from 1989-10-01 through 2009-09-30 inclusive. The eligible frame follows the published 531-gauge list, `frac_snow ≤ 0.10`, valid finite attributes and 7,305 complete, nonconstant daily observations per series. Accept discharge QA `A` and `A:e` and valid zeros. Use the release calendar dates with leap days and no imputation.

For each variable use additive residuals from OLS with an intercept and sine and cosine at the first three harmonics of 365.2425 days, with epoch 1980-01-01. The high and low bands use the staged SciPy fourth-order Butterworth SOS and zero-phase `sosfiltfilt` with odd padding and default pad length. Use exact cutoffs. Broadband uses the same harmonic residuals. Drop 365 filter-edge days on each side for all representations. Retain the reviewed central analysis slice by trimming another 365 days per side. Standardize each representation and variable on the common **5,845 days, 1991-10-01 through 2007-10-01**, using its population SD. The regression has 5,842 dates after three startup rows. Timing and reference CCF use the common **5,755 target dates, 1991-11-15 through 2007-08-17**, after trimming a further 45 days per side.

| Representation | Period range | Cutoffs, cycles/day | Primary signed radius | Shared signed radius |
| --- | --- | --- | --- | --- |
| High | 3–10 days | 1/10 to 1/3 | ±5 days | ±45 days |
| Low | 30–240 days | 1/240 to 1/30 | ±45 days | ±45 days |
| Broadband | Daily anomalies | All | ±45 days | — |

## Estimators and comparisons

**MB-VLGC and broadband VLGC.** Run both directions with fixed regression order 3, signed alignment, native nominal `alpha=0.05` and `gamma=0.5` using the authoritative notebook. The experiment adapter passes a separate alignment radius to the notebook following relation and uses the existing inclusive DTW window conversion once. The notebook selects the maximum absolute signed CCF anchor, flips X for a negative correlation with nonnegative anchor, uses the native signed CCF fallback for a negative anchor, and otherwise selects the hybrid CCF/DTW alignment. All native regression indexing is retained.

Export native F, nominal p, BICs, BIC ratio and all three base flags. The primary band and broadband flags use the same notebook enhanced decision, which combines the gamma flag `XgCsY` and F-test flag `XgCsY_ftest` by OR. Use the notebook's native cross-band aggregation with the two prespecified daily bands supplying successful inputs when their externally filtered arrays and model fits pass verification. The notebook's EEG frequency quality thresholds are inapplicable to these daily bands. With two successful bands the native directional decision is positive when either band is positive. Report partial native output on fit failure alongside the primary bookkeeping rule below. Native probabilities and confidence values describe algorithmic outputs after adaptive retrospective alignment. They have no formal causal calibration.

**Conventional CCF.** Calculate Pearson correlation of Y(t) with X(t−lag) at every signed lag on the common 5,755-day target interior. Use the matching primary or shared horizon, choose the maximum absolute correlation, and break exact ties by smallest absolute lag then smaller signed lag. Report lag, signed correlation, full curve, cap hits, and competing maxima within 0.01 in absolute correlation and at least two days from the peak, counting endpoints as one-sided maxima. This reference shares the signals and concept of a CCF anchor with MB-VLGC. Agreement can corroborate a timing contrast within this case study.

**GG.** Apply `grangers` 0.1.0 unconditional bivariate Geweke spectra and its native unconditional significance procedure to the same standardized broadband precipitation and discharge and dates. Fit with `p=0`, Schwarz criterion (SC), maximum order 45, VAR `type="none"`, `nboots=1000`, `conf=0.95`, `ts_boot=1` and `bp=NULL`. The zero-mean anomaly inputs suit the no-intercept specification, which also matches the native bootstrap routine's internally called observed spectrum. The package selects its VAR order on the observed and bootstrapped inputs and supplies the frequency grid and pointwise and Bonferroni-option outputs. Use one fit per pair for both directions. Summarize its full spectrum and bins inside the same closed high and low passband edges, with means, peaks, thresholds, flagged-bin counts, and the proportion of usable bootstrap fits. Report the package's Bonferroni-option flags and also show the pointwise flags. These are the package's own significance conventions. Seed each gauge with 20261215 plus its one-based index in lexically sorted gauge IDs, using R Mersenne-Twister/Inversion/Rejection. Report GG coverage independently of MB-VLGC.

## Predictions and scoring

| Prediction | Evaluation fixed before fitting |
| --- | --- |
| P1 | At least 70% forward MB-VLGC detection (≥21 of 30). |
| P2 | At most 10% reverse MB-VLGC detection (≤3 of 30). Reverse predictability is a diagnostic because persistence, drivers shared by both variables, and retrospective filtering and alignment can create reverse signal. |
| P3 | Forward low-band characteristic alignment minus high-band alignment is at least one day in at least 60% of the full cohort (≥18 of 30). Apply the same calculation separately to the shared 45-day horizon. |
| P4 | Report Spearman rho between BFI and forward low-band characteristic alignment, the original **0.20** target, and the number of usable gauges out of 30. The point comparison is exploratory. |
| P5a | Report the paired forward detection-rate difference (MB-VLGC minus broadband VLGC), with a target of at least five percentage points. With 30 gauges this requires a net gain of at least two. |
| P5b | Assess whether the band alignments add independently meaningful temporal characterization beyond the broadband scalar. Use P3 and shared-horizon persistence, CCF ordering and peak competition, representative trajectories and the hydrological evidence below. Report what the hybrid adds beyond the CCF peaks and where the references disagree or offer equally clear timing. The assessment uses these converging observations without a new statistical test. |

A technical failure gives zero detection credit for its method, gauge and direction in the 30-gauge rates. Both MB bands must complete for primary directional credit. Report positive, negative and failed counts separately, paired valid-fit coverage, and how many failures could change a threshold conclusion. Timing uses the floating mean of the notebook's **selected hybrid** trajectory over all timing-interior dates for each successful fit, irrespective of detection. A negative-anchor fallback contributes its signed constant trajectory to the same mean, carries an explicit flag, and indicates a signed CCF lead in the opposite direction. Zero, polarity flips and cap hits stay in the summaries. Report counts for each and the ordering count that involves negative alignment. A missing member of a pair earns zero P3 credit and reduces pair coverage. Also show complete-pair rates with their denominator. For P4 use complete BFI/low-alignment pairs with average ranks for ties. Rho is undefined for fewer than two usable pairs or a constant rank vector. Timing summaries give coverage, median, quartiles, IQR, SD, zero share, native anchor and correlation, absolute anchor cap hits, selected-lag horizon shares, DTW path radius occupancy, and actual regression source offsets. Report uncertainty about interpretation through these diagnostics and comparison results.

For P5b, a short-timescale precipitation–flow response has hydrological precedent, and storage, recession and antecedent wetness can contribute slower variability. Longer-period coupling can reflect seasonal forcing and shared storage dynamics. Evaluate whether the signed timing patterns are consistent with these mechanisms in the selected basins. Phase-locked seasonal harmonics are removed, while zero-phase filtering uses future values and the hybrid alignment is target-adaptive. The characteristic alignment describes the fitted retrospective mapping and can differ from effective regression offsets. It is a statistical timing descriptor. The evidence is insufficient to identify groundwater transit time or separate routing, storage and shared forcing. [Carey et al. 2013](https://doi.org/10.1002/wrcr.20469) · [Zabaleta and Antigüedad 2013](https://doi.org/10.5194/hess-17-211-2013) · [Kirchner 2009](https://doi.org/10.1029/2008WR006912)

The frozen machine-readable configuration, cohort ledger and input hashes accompany this protocol. The retained investigation records the data and literature provenance. Report all P1–P5 results and every selected gauge, including failures. This execution comprises the primary comparisons and shared-horizon sensitivity. [CAMELS-US data release](https://zenodo.org/records/15529996) · [CAMELS attributes](https://doi.org/10.5194/hess-21-5293-2017)
