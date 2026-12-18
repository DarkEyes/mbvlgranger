# MB-VLGC GG comparison and component-pair validation

17 December 2026 · Author review

**The evidence supports presenting MB-VLGC as a way to describe the timing of fitted relationships between components.** Standard spectral GG already resolves frequency-specific predictability and showed the strongest ranking separation on the frozen synthetic comparison. The controlled cross-band extension passed its implementation checks and failed its detection criteria. The CAMELS off-diagonal results are exploratory.

| Task | Outcome | New estimates |
|---|---|---:|
| A. GG comparison | Both directions recovered or reconstructed for all 30 CAMELS and 210 synthetic pairs. Legacy GG decisions preserved. Band-averaged inference remains unresolved. | 240 observed VARs, 0 bootstrap fits |
| B. Controlled component pairs | Correctness checks passed. Cross-band detection failed both directional criteria. Full coverage. | 360 primary pairs |
| C. CAMELS component pairs | Both 2 × 2 orderings completed at the frozen shared horizon, with full coverage. | 120 off-diagonal pairs, 120 diagonals reused |

In total, there were **720 primary estimates and 12 small deterministic fixture estimates**. The six-fixture pass was executed twice, before and after adding diagnostic capture. The constant-source fixture stopped before model estimation each time. Each VLGC pair uses the same restricted and unrestricted regressions as the notebook. No thresholds, packet design, bands or search limits were changed after inspecting experimental detections. [Fit verification](provenance/verification.log) · [Frozen synthetic design](b_synthetic/pre_fit_freeze.json)

## A. Frequency-resolved GG on the frozen data

GG fitted broadband inputs in both studies. CAMELS classified the frozen high and low bands by the presence of a flagged bin in the relevant interval of that one broadband spectrum. The effective CAMELS VAR used an intercept, despite the nominal `type="none"` argument. The installed package also used marginal innovation variance in its added spectral term. The continuous results below use the residual-orthogonalized Geweke definition and preserve the package-native values alongside it. One synthetic VAR crossed the unit-root boundary by about 1.4 × 10⁻⁷. Its spectrum is flagged, and excluding that case leaves the GG ranking results unchanged. [Executed methodology and literature](a_gg/methodology.md) · [Native parity](a_gg/native_spectrum_parity.csv)

### CAMELS within-band GG and matched VLGC

| Period band | Median standard GG P → Q | Median standard GG Q → P | Basins with larger forward GG | Native GG adjusted flags forward / reverse | Primary VLGC enhanced forward / reverse |
|---|---:|---:|---:|---:|---:|
| 3–10 days | 0.02556 | 0.00348 | 20/30 | 25/30 · 16/30 | 30/30 · 30/30 |
| 30–240 days | 0.03310 | 0.00588 | 23/30 | 23/30 · 15/30 | 30/30 · 30/30 |
| Broadband | 0.02208 | 0.00370 | 21/30 | 26/30 · 17/30 | 28/30 · 27/30 |

The CAMELS GG values are bandwidth-normalized integrals in cycles/day. The forward medians exceeded the reverse medians in all three bands, with substantial variation across basins. Native flags were benchmark outputs from the original bootstrap rule. The last column reports the native per-representation decision from the original VLGC settings, with both shared-horizon band fits also available in the matched export. [Basin rows](a_gg/camels_band_results.csv) · [CAMELS comparison summary](a_gg/camels_band_summary.csv)

### Synthetic component comparison

Each positive column has 30 pairs and each control column has 150. For the legacy scores, a band count means at least one already-adjusted frequency falls in the band. The MB-VLGC column uses the nominal signed-search, per-band F-test threshold from A3.

| Effective band | Median standard GG fixed / variable / independent | GG–BC flags fixed / variable / independent | Native GG adjusted flags fixed / variable / independent | MB-VLGC nominal F flags fixed / variable / independent |
|---|---:|---:|---:|---:|
| 1.25–20 Hz | 0.30907 · 0.30315 · 0.000263 | 29 · 29 · 8 | 30 · 30 · 1 | 24 · 25 · 38 |
| 20–60 Hz | 0.13839 · 0.14233 · 0.000264 | 30 · 30 · 8 | 30 · 30 · 1 | 29 · 30 · 41 |
| 60–100 Hz | 0.15131 · 0.14514 · 0.000273 | 28 · 29 · 8 | 30 · 30 · 1 | 28 · 28 · 48 |

In each band, the ROC AUC of forward standard GG against the 150 independent controls was **0.9998–1.0000**, versus **0.8649–0.9271** for the archived MB-VLGC F statistic, across the fixed and variable positive regimes. These are descriptive rankings on this frozen cohort. The benchmark's archived whole-case decisions for those 210 pairs were 60/60 positives with 8/150 control flags for BC and 60/60 with 1/150 for native bootstrap. The accepted A3 signed Fisher combination yielded 60/60 positives and 86/150 control flags on the same set, where every control received the same three-band decomposition as the positives. [Synthetic matched rows](a_gg/synthetic_band_results.csv) · [Threshold-free comparison](a_gg/synthetic_threshold_free.csv) · [Frozen whole-case decisions](a_gg/synthetic_native_case_decisions.csv) · [Strength figure](figures/gg_strength.png)

A frequency average cannot be assigned a p-value from the saved thresholds or pointwise flags. The native bootstrap used the quantile of each replicate's full-grid median as a threshold on individual observed bins. No replicate spectra were available. An independently validated test of the band-average statistic would require a justified directional null, compatible spectra or a model-specific projection calculation. In a stable, finite-order bivariate VAR the exactly zero interval-average null entails overall directional noncausality. Tests weighted to different bands can still differ in power. [Barnett and Seth (2011)](https://doi.org/10.1016/j.jneumeth.2011.08.010) · [Gutknecht and Barnett (2023)](https://doi.org/10.1093/biomet/asad009)

## B. Controlled cross-band validation

### Generator and checks

The source and target each contain one main packet train, an independent train in the other frequency band, and additive independent white noise. Carrier frequencies are randomized around 14 or 42 Hz. The packet centers, amplitude and phase are drawn per realization. The source–target packet center lag is 45 samples. Same-band target packets copy their source with that delay. Cross-band packets compress or dilate the known source-index mapping by a factor of 3 within each packet. Connecting the packet boundaries by monotone bridges keeps the full mapping bounded and continuous on the usable sample indices. Piecewise-linear interpolation uses past source samples only, with both bracketing samples checked strictly before the target date. On the silent first sample the target packet contribution is set directly to zero. The controls use an independent donor with the same frequency, packet and delay construction as its corresponding profile. They preserve the mixture of frequency content and packet structure while using independent source and donor timings, phases, envelopes, nuisance packets and noise streams. No external modulation realization is shared. The causal positive packet timing is inherited through its generating map.

The notebook's zero-phase fourth-order Butterworth filter was applied at 7–21 and 30–55 Hz. A fit uses signed search with maximum horizon 96 samples, the notebook's inclusive DTW and a fixed three-lag regression. Fixed order supplies the same 2,045 regression rows to all four pairs. Alpha is 0.05 and the strict BIC ratio threshold is 0.50. The notebook's enhanced flag is the union of the BIC-ratio and nominal F flags. Each native positive here also met the nominal F criterion. The fixed-lag reference is the signed maximum-absolute Pearson CCF on a common interior target support, using the same search cap. The wrapper passed same-band notebook parity for F, p, BIC ratio, decision and selected trajectory. The different-slot fixture recovered +2 and −2 samples, or ±0.008 seconds, under the two input orderings. The regression audit verifies the actual predictor indices and reports contemporaneous uses separately. [Config](b_synthetic/config.json) · [Fixture results](b_synthetic/fixture_results.json) · [Input fingerprints](b_synthetic/input_fingerprints.csv)

### Detections

Rows are source components and columns are target components in the figure. The table aggregates by truth. “Unintended” refers to the generator's label and may contain small spectral projections of the coupled packet. Independent controls provide the direct null benchmark.

| Case group | Accepted output type | Native / nominal F positives | Bonferroni positives | Holm positives |
|---|---|---:|---:|---:|
| Same-band positives | Intended | 30/30 | 30/30 | 30/30 |
| Same-band positives | Unintended | 51/90 | 48/90 | 51/90 |
| Cross-band positives | Intended | 11/30 | 11/30 | 11/30 |
| Cross-band positives | Unintended | 62/90 | 60/90 | 60/90 |
| Independent controls | All four pairs | 74/120 | 67/120 | 71/120 |

All 360 fits and CCF references completed. The component labels give 41 true positives, 19 false negatives, 187 false positives and 113 true negatives. Of the false positives, 74 came from independent pairs, and **all 30 independent cases** had at least one positive even after either adjustment. Diagonal cells of the independent matrices contributed 53/60 flags and off-diagonal cells 21/60. The adjustments act on four nominal p-values within each case and do not calibrate p-values after adaptive alignment. The median BIC ratios were 0.1595 for intended same-band pairs, −0.0107 for intended cross-band pairs and −0.0046 on independent pairs. The CSV retains raw F, p, BIC components, ordinary BIC preference and the separate strict ratio flag. [Fit rows](b_synthetic/fits.csv) · [All detection matrices](b_synthetic/component_summary.csv) · [Matrix figure](figures/synthetic_matrix.png)

Low → high detected 6/15 against 0/7 in the corresponding independent profile cell, with an unintended diagonal reaching 13/15 on the positives. High → low detected 5/15 against 3/8 in its matched control cell, with an unintended diagonal reaching 14/15. Neither intended cross-band cell reached a majority or exceeded the biggest unintended rate on its stratum. The same-band pair detected all intended positives, with specificity limited by the 7/8 low–low and 7/7 high–high matched control cells. [Acceptance checks](b_synthetic/intended_pair_acceptance.csv)

### Validity and timing

- In cross-band cases the isolated main processes had at least **95.15%** of their spectral energy in the designed band. The largest raw opposite-band fraction was **0.029%**. The largest opposite-filter main power was **0.036%** of intended-filter main power and **0.019%** of the opposite-component nuisance power. Because the nuisance components are independent by construction and no shared periodic carrier, phase or external envelope is injected, the wrong-band fits contain small leakage and substantial genuinely unrelated structure. The frequency separation check passed. The high rates on completely independent pairs show that leakage is unnecessary for spurious flags. Residual projection in unintended cells remains possible. [Spectral diagnostics](b_synthetic/spectral_audit.csv) · [Filter response](b_synthetic/filter_response.csv)
- Generated packet activity was confined to the interior. The first and last 192 samples together contain at most **9.8 × 10⁻⁸** of the intended-filter main-process energy and **1.6 × 10⁻⁶** of the leaked main-process energy across the dataset. All 11 intended cross-band flags and all 74 independent flags had positive unrestricted-versus-restricted RSS improvement in the interior of the original regression. The median endpoint gain share was −3.0% for cross-band intended flags and +1.0% on the independent flags. These are diagnostics on the original residuals and do not make the zero-phase analysis prospective or eliminate its use of future raw samples during filtering.
- CCF recovered the 45-sample true lag in all 30 same-band cases. Median active-packet absolute errors of the hybrid were 1.00 sample for low → low and 0.14 for high → high, against zero for CCF. For low → high the hybrid and CCF medians were 43.27 and 44.00 samples. For high → low they were 48.00 and 41.00. The hybrid had lower error in eight of 15 trials per cross-band direction, with large errors overall. The median case in each cross-band direction had all true packet lags above its native anchor. Fifteen of the 30 intended cross-band fits used negative-anchor fallback. The observed pattern is consistent with fixed-lag CCF failing to align different carrier rates, then constraining DTW through a small or negative anchor. Noise, narrowband periodicity, the target-adaptive selection and use of contemporaneous values are additional limitations. [Paired alignment statistics](b_synthetic/alignment_summary.csv) · [Fixed first-case examples](figures/synthetic_alignment.png)

## C. CAMELS shared-horizon component pairs

All 30 frozen basins were evaluated in both orderings on the frozen 5,845-day fit input window and its corresponding 5,842 regression rows. The 3–10 and 30–240 day bands, signed search, inclusive DTW, **H = 45 days** and **p = 3** match the archived shared analysis. The 120 diagonal rows and traces were reused after archive verification. The same wrapper supplied 120 new off-diagonal fits. All 240 component pairs and CCF references were usable.

| Ordering | Source → target band | Native flags | Median signed lag (days) | Median within-basin lag IQR (days) | Negative-anchor fallback | Median BIC ratio |
|---|---|---:|---:|---:|---:|---:|
| P → Q | High → high | 30/30 | 0.00 | 0.00 | 1/30 | 0.05003 |
| P → Q | High → low | 8/30 | +1.26 | 2.00 | 14/30 | −0.00446 |
| P → Q | Low → high | 19/30 | +0.57 | 1.00 | 6/30 | +0.00048 |
| P → Q | Low → low | 30/30 | +2.06 | 3.00 | 0/30 | +0.00845 |
| Q → P | High → high | 30/30 | 0.00 | 0.00 | 7/30 | +0.05365 |
| Q → P | High → low | 5/30 | −1.00 | 0.00 | 19/30 | −0.00446 |
| Q → P | Low → high | 14/30 | −2.00 | 0.00 | 15/30 | −0.00446 |
| Q → P | Low → low | 30/30 | −3.00 | 0.00 | 30/30 | +0.05352 |

The new forward low → high cell had the most off-diagonal flags, while its median BIC improvement was small. All reverse low → low fits used contemporaneous discharge for their first source regressor under fallback, even though the reported alignment was negative. This distinguishes signed temporal ordering from binary prediction. Reverse off-diagonal fallbacks were also common. Off-diagonal results describe retrospective predictive fits on filtered time series and provide no direct evidence of physical cross-frequency coupling. [Basin summaries](c_camels/basin_summary.csv) · [Per-pair fits](c_camels/fits.csv) · [Aggregate heatmaps](figures/camels_matrix.png)

### Original predictions recovered

| Prediction | Frozen outcome |
|---|---|
| P1 | Met. Forward MB-VLGC 30/30, versus the prespecified ≥70%. |
| P2 | **Missed.** Reverse MB-VLGC 30/30, versus the ≤10% ceiling. All 30 fits were usable. The supplementary Fisher decision also gave 30/30 reverse positives. |
| P3 | Met. Forward low-minus-high hybrid lag ≥1 day in 27/30, under both primary and shared horizons. CCF showed the ordering in 30/30. |
| P4 | Exploratory. Spearman ρ = **0.4331479421579533**, with 30 BFI and forward primary low-band lag pairs. The separately computed two-sided asymptotic p was 0.016803445192878536, without spatial adjustment. |
| P5a | Met under the native definition. MB-VLGC 30/30 vs broadband 28/30, an advantage of 2/30 or 6.67 percentage points. The supplementary Fisher versus legacy BIC-ratio definitions yielded 30/30 vs 1/30. |
| P5b | The median forward low-minus-high contrast was 1.948 days for the hybrid and 3 days for CCF, differing by ≥1 day in 17/30. The hybrid provides a time-resolved mapping with a nonzero low-band lag IQR in all 30 cases. The comparison provides limited evidence of a timing accuracy advantage over CCF. |

[Original prediction tables](c_camels/frozen_predictions/) · [Original per-basin CCF peaks](c_camels/frozen_predictions/references.csv) · [Exact P4 and P5b values](c_camels/frozen_predictions/p4_and_p5b.json) · [Signed direction and fallback counts](c_camels/frozen_predictions/signed_temporal_ordering.csv)

## Manuscript review

- **Supported.** Standard spectral GG describes frequency-specific linear predictability. On this synthetic subset it separates known positives from independent controls very well. MB-VLGC supplies a characteristic signed lag, a per-time-point selected alignment and the source dates entering the regression. CAMELS supports reporting a within-band timing contrast. CCF already recovers the main high/low ordering.
- **Requires qualification.** A component-pair matrix is an implementable extension that can be used to describe retrospective fits. The signed trajectory is a fitted object and can include a fallback value different from the regression offsets. Time variation in a fitted trajectory does not by itself establish changing physical response times. The detection methods, thresholds and continuous scales are different. The frozen finite-order spectral model estimates frequency-averaged predictive strength, with inference on that average still pending.
- **Unsupported by this evidence.** Reliable cross-band detection with signed inclusive-DTW VLGC, globally superior aggregate detection, a robust timing accuracy advantage over CCF, physical cross-frequency coupling in CAMELS, and nonlinear cross-frequency coupling. The estimator remains linear in the aligned regressors.
- **Tables and figures for review.** Retain accepted Tables 1–2. Consider the GG strength figure and compact CAMELS within-band comparison as companion evidence. The cross-band control matrix and alignment figure document the negative validation result. The paired CAMELS heatmaps fit an exploratory appendix if they are accompanied by reverse flags, fallback counts and the controlled failure. [GG strength](figures/gg_strength.png) · [Controlled matrix](figures/synthetic_matrix.png) · [Alignment examples](figures/synthetic_alignment.png) · [CAMELS heatmaps](figures/camels_matrix.png)

## Handoff and preservation

The isolated workspace is `<local-path>

The before/after snapshot matched 4,713 accepted workspace paths and 93 paths in the separate GitHub checkout, including byte hashes for regular files and recorded targets for symlinks. Both recorded Git HEADs and pre-existing status entries matched. The primary workspace has one new untracked directory, `gg_component_validation/`. The manuscript, Tables 1–2, frozen bundles, estimator defaults and prior local changes remain preserved. There were no commits, pushes or external uploads. The remaining analytical blocker is calibrated band-averaged GG inference, given the archived evidence and bootstrap budget. [Reproduction README](README.md) · [Preservation verification](provenance/preservation.log) · [Before](provenance/before.json) · [After](provenance/after.json)
