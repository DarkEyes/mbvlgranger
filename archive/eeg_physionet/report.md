# PhysioNet resting EEG at 160 Hz

18 December 2026 · Author review

**The published S001R01 F1 → FC1 GC value reproduces to its reported precision.** That ordering also had the larger GC and broadband GG strength in all ten subjects in both resting conditions. MB-VLGC added time-resolved fitted alignments, but their within-band medians agreed with fixed-lag correlation in every case. Its native Fisher rule flagged almost every surrogate. The legacy FC5 → FC3 comparison had zero combined flags against the circular-shift reference. The tested cross-band candidates gave no repeatable result across conditions. [Primary comparison table](results/comparison_table.md) · [Execution record](execution.md)

## Published finding and data provenance

| S001R01 input, VAR(19) | F1 → FC1 log GC | FC1 → F1 log GC | Published forward |
| --- | ---: | ---: | ---: |
| Full 61 s, recorded reference | **0.918423** | 0.174001 | 0.92 |
| Paper’s offset windows, recorded reference | **0.007838** | 0.019412 | 0.008 |
| Full 61 s, common average | 0.569478 | 0.018998 | — |a
| Full 61 s, 60 Hz notch | 0.931208 | 0.168626 | — |

The numerical reproduction uses the exact EDF, native clock, the specified order, and the paper’s nested residual-variance ratio. The window control pairs FC1 at 0–14.4 s with F1 at 28.8–43.2 s. Both forward results round to the paper’s numbers. The paper mentions offline preprocessing without a complete specification. Its exact preprocessing and fitting workflow therefore remain unverified. The common-average sensitivity shows that the absolute strength can depend substantially on reference choice even when the direction of greater strength persists. [Published article](https://www.mdpi.com/1999-4893/17/11/517) · [Numeric replay and diagnostics](results/paper_gc.csv)

All 20 EDF hashes matched PhysioNet, and all recordings contained 9,760 samples at 160 Hz, 64 channels, and a rest annotation. The archived local EDF is byte-identical to S001R01. Its 15,250-row FC5/FC3 CSV has a 250 Hz grid. Resampling those native EDF channels with MNE reproduced the historical CSV to a maximum absolute difference of 10⁻¹⁶ V, confirming the channel order and derivative. Every new fit used native samples. S001–S010 were frozen before fitting, and S002–S010 provide nine additional subjects independent of the paper’s index subject. [PhysioNet dataset](https://physionet.org/content/eegmmidb/1.0.0/) · [EDF coverage](results/edf_manifest.csv) · [Historical CSV check](results/legacy_provenance.json)

## Reproducibility and frequency-specific predictability

| Comparison at 118.75 ms | Eyes open | Eyes closed |
| --- | ---: | ---: |
| F1/FC1 median GC, forward / reverse | 0.571 / 0.087 | 0.594 / 0.095 |
| F1/FC1 forward GC larger | 10/10 | 10/10 |
| F1/FC1 median broadband GG, forward / reverse | 0.569 / 0.083 | 0.592 / 0.094 |
| FC5/FC3 median GC, forward / reverse | 0.047 / 0.088 | 0.044 / 0.086 |
| FC5/FC3 forward GC larger | 0/10 | 1/10 |
| FC5/FC3 median broadband GG, forward / reverse | 0.045 / 0.069 | 0.042 / 0.075 |

The F1 asymmetry persisted at the 50 and 200 ms horizons. At 118.75 ms the subject-level forward-minus-reverse contrasts correlated across conditions with Spearman ρ = 0.93 for GC and 0.88 for GG. Among S002–S010, the forward contrasts remained larger for all nine in both conditions, with ρ = 0.92 and 0.85. The median within-subject closed-minus-open change for the held-out nine was +0.0021 in GC contrast and −0.0018 in GG contrast. Alpha’s share of 1–45 Hz power increased with eye closure at all four electrodes in all ten subjects. This strong spectral state difference coexisted with the persistent F1 directional asymmetry. The resting recordings were collected in fixed run order, so these paired contrasts are descriptive. [Subject-level contrasts](results/cohort_reproducibility.csv) · [Paired directions](results/paired_directional_strength.csv) · [Welch powers](results/observed_power.csv)

Both directions flagged on primary nominal GC, adjusted GG–BC and native MB-VLGC in all 40 pair-recordings. Against the circular-shift maxima, GC and broadband GG retained 78/80 and 79/80 directional cases, respectively. MB-VLGC retained **40/40** directional F1/FC1 cases and **0/40** FC5/FC3 cases. S001’s phase controls gave the same aggregate split, 4/4 versus 0/4. The native MB Fisher rule flagged **3,114/3,120 circular-shift** and **312/312 phase-randomized** directional null fits. The native threshold is poorly calibrated for these EEG fits. The empirical tests use 39 draws each and retain that finite resolution. [Per-recording comparisons](results/broadband_comparison.csv) · [Empirical tests](results/empirical.csv) · [Nominal null flags](results/nominal_surrogate_flags.csv)

### Within-band comparison for F1 → FC1

The frequencies below are delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz) and low gamma (30–45 Hz). GG evaluates one broadband VAR and MB-VLGC refits each filtered component. Strength and flag counts describe different estimands.

| Band | Median standard GG | GG shift flags | VLGC shift flags |
| --- | ---: | ---: | ---: |
| Delta | 0.440 | 20/20 | 0/20 |
| Theta | 0.462 | 20/20 | 1/20 |
| Alpha | 0.352 | 20/20 | 7/20 |
| Beta | 0.317 | 20/20 | 19/20 |
| Low gamma | 0.350 | 20/20 | 20/20 |

GG had its largest forward median in theta, while the empirical VLGC flags concentrated in beta and low gamma. This difference does not establish a second physiological link. In all 20 F1 → FC1 gamma fits, the fixed CCF and selected median were −2 samples (−12.5 ms), and the regression used the same-row first source observation throughout. The forward and reverse Fisher scores also changed their relative ordering on S001 when the VL regression order moved from three to eight. The p = 19 residual portmanteau test flagged serial structure in 40/40 recorded-reference VARs, despite all fits being stable. The spectral results quantify fitted predictability in adjacent, highly correlated scalp channels. Shared reference, volume conduction and common inputs remain plausible contributors. [Band comparison](results/band_comparison.csv) · [Full VAR diagnostics](results/observed_var.csv) · [Configuration sensitivity](results/configuration_sensitivity.csv) · [EEG Granger interpretation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4339347/)

## What MB-VLGC adds to timing

At the primary horizon, the within-band selected median matched the fixed CCF peak in **400/400** directions and bands. In 304/400 the shared value was zero. Selected lag IQR was nonzero in 41/400 fits, and 48/400 used negative-anchor fallback. Changing the signed horizon among 8, 19 and 32 samples changed **none** of the within-band anchors, selected medians, IQRs or fixed CCF peaks. The time-resolved path describes which source rows entered the fitted association. It does not improve the median-lag result here.

In S001R01 alpha, F1 → FC1 had a +6.25 ms median and a 6.25 ms IQR. The fixed CCF peak was +6.25 ms, and 43.6% of first fitted source terms used the same row. In reverse alpha, the selected −6.25 ms anchor invoked fallback and all first source terms used the same row. For beta the correlation peak and selected alignment were zero in both directions, while the regression’s first source terms used the preceding sample. This distinction is visible in the trajectories and prevents reading a selected alignment as a transmission delay. The zero-phase component filter also uses future raw samples. [S001 alignment](results/figures/s001_alignment.pdf) · [Cohort alignment](results/figures/cohort_alignment.pdf) · [Lag-horizon comparisons](results/lag_horizon_sensitivity.csv) · [S001 GG spectra](results/figures/s001_gg_spectra.pdf)

## Cross-frequency checks

Both separated components, alpha 8–12 Hz and beta 16–26 Hz, passed the screening rules for all 40 recorded-reference pair-recordings. Minimum band power share was 2.44% and the zero-phase filter-response overlap was 0.00055. At the primary horizon **49/160** directional off-diagonal fits flagged under the native VLGC decision and **5/160** exceeded the circular-shift off-diagonal maximum at p ≤ 0.05. All five were alpha → beta. None repeated in the same participant, electrode ordering and band ordering across eyes-open and eyes-closed recordings. Four of the five lost their nominal flag at one of the other horizons. Their maximum-absolute correlations were only 0.00048–0.00180. The S001 phase and circular tests each gave 0/16 off-diagonal flags. For example, S001R01 F1 alpha → FC1 beta had a nominal flag with F ≈ 137.25 and empirical p = 0.075 against shifts and 0.175 against phases. The larger-horizon native sign and F changes, tiny unaligned correlations and weak repeatability provide no stable support for a cross-frequency relationship. These linear component fits address a different estimand from phase–amplitude coupling. [Cross-band screening](results/observed_cross_screen.csv) · [Observed component matrices](results/observed_vl.csv) · [Surrogate comparisons](results/empirical.csv)

## Additional motor-imagery benchmark

The 2019 study is feasible as an **approximate qualitative motor-imagery comparison** with public unilateral imagery runs. Exact source-level map replication remains underdetermined given the accessible preprocessing, inverse, trial and inference details. The study uses cue-locked multivariate conditional time-frequency GG of source ROIs. Its preprint contains a simpler five-electrode scalp comparison and candidate coordinates. No imagery fits were attempted. [Feasibility assessment](mi_feasibility.md) · [Published study](https://doi.org/10.1109/TBME.2019.2906688)

[Full results collection](reproduction.md) · [Prespecified protocol](protocol.md) · [Reproducible execution](execution.md)
