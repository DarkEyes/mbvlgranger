# CAMELS-US · PCMCI+ comparative extension

17 December 2026

**Broadband VLGC recovered all 25 basins with a forward lagged PCMCI+ edge.** Forward detection counts were 28/30 for VLGC, 26/30 for archived Granger–Geweke (GG) and 25/30 for PCMCI+. All three flagged 23 basins. VLGC and PCMCI+ agreed in 27/30, while GG and PCMCI+ agreed in 25/30. The results establish overlap on the frozen cohort. Ground-truth links are unavailable, and reverse detections limit claims about directional reliability. [Basin decisions](results/basin_decisions.csv) · [Paired counts](results/agreement.csv)

## Proposed Table 7 · Precipitation → streamflow

| Representation | PCMCI+ native | PCMCI+ Holm | GG adjusted | VLGC native |
| --- | ---: | ---: | ---: | ---: |
| **Broadband** | **25/30** | **19/30** | **26/30** | **28/30** |
| High frequency, 3–10-day periods | 27/30 | 26/30 | 25/30 | 30/30 |
| Low frequency, 30–240-day periods | 1/30 | 1/30 | 23/30 | 30/30 |
| Integrated MB-VLGC | — | — | — | 30/30 |

Broadband is the primary comparison. PCMCI+ counts a basin when its native graph has at least one directed cross-variable edge at a positive lag in the specified direction. GG retains the archive's adjusted any-bin decision. Its high- and low-band flags come from bins in the same broadband VAR spectrum. VLGC uses the archived primary enhanced decision per representation. The integrated row carries forward the archived MB-VLGC decision. [Standalone proposed Table 7](results/proposed_table_7.md) · [Detection summary](results/detection_summary.csv)

## Reverse direction and paired decisions

| Representation | PCMCI+ native | PCMCI+ Holm | GG adjusted | VLGC native |
| --- | ---: | ---: | ---: | ---: |
| **Broadband** | **13/30** | **10/30** | **17/30** | **27/30** |
| High frequency | 26/30 | 26/30 | 16/30 | 30/30 |
| Low frequency | 0/30 | 0/30 | 15/30 | 30/30 |
| Integrated MB-VLGC | — | — | — | 30/30 |

In the high band, PCMCI+ found positive-lag edges in both directions in 24/30 basins. Lagged streamflow-to-precipitation detections express relationships in the fitted observations. Shared weather, omitted variables and, for component analyses, use of future raw observations by the zero-phase filters limit a physical feedback interpretation. [Reverse-direction supplement](results/supplement_reverse_direction.md) · [Basin decisions](results/basin_decisions.csv)

| Direction | Representation | Comparator | Both detect | PCMCI+ only | Comparator only | Neither | Agree / discordant |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| P → Q | Broadband | GG | 23 | 2 | 3 | 2 | 25 / 5 |
| P → Q | Broadband | VLGC | 25 | 0 | 3 | 2 | 27 / 3 |
| P → Q | High | GG | 24 | 3 | 1 | 2 | 26 / 4 |
| P → Q | High | VLGC | 27 | 0 | 3 | 0 | 27 / 3 |
| P → Q | Low | GG | 1 | 0 | 22 | 7 | 8 / 22 |
| P → Q | Low | VLGC | 1 | 0 | 29 | 0 | 1 / 29 |
| Q → P | Broadband | GG | 12 | 1 | 5 | 12 | 24 / 6 |
| Q → P | Broadband | VLGC | 13 | 0 | 14 | 3 | 16 / 14 |
| Q → P | High | GG | 13 | 13 | 3 | 1 | 14 / 16 |
| Q → P | High | VLGC | 26 | 0 | 4 | 0 | 26 / 4 |
| Q → P | Low | GG | 0 | 0 | 15 | 15 | 15 / 15 |
| Q → P | Low | VLGC | 0 | 0 | 30 | 0 | 0 / 30 |

All rows use 30 paired decisions. The three forward broadband basins flagged by GG and VLGC alone were 01644000, 03455500 and 08066200. PCMCI+ and VLGC alone flagged 05508805 and 07291000. [Paired counts and coverage](results/agreement.csv) · [Per-basin decisions](results/basin_decisions.csv)

## Lag-zero graph and sensitivity

| Representation | P → Q | Q → P | Unoriented (`o-o`) | Conflicting (`x-x`) | Absent |
| --- | ---: | ---: | ---: | ---: | ---: |
| Broadband | 20 | 3 | 1 | 6 | 0 |
| High frequency | 12 | 11 | 3 | 4 | 0 |
| Low frequency | 4 | 0 | 0 | 26 | 0 |

The native graph marks preserve orientation uncertainty. The lag-zero ParCorr statistics and p-values describe the adjacency. The lagged detection counts exclude these same-day links. [Basin-level contemporaneous results](results/contemporaneous_edges.csv) · [PCMCI+ method](https://proceedings.mlr.press/v124/runge20a.html)

The prespecified Holm sensitivity pools both directions across all positive lags within each basin and representation. Each family has 90 p-values for broadband and low frequency, or 10 for high frequency. It retains native edges with adjusted p ≤ 0.01, leaving 147 of 175 edges. Broadband forward detection drops from 25 to 19 basins and reverse detection from 13 to 10. The output p-values come from the adaptive PCMCI+ procedure, including PC1 screening values for excluded lags. This is a threshold sensitivity analysis. It supplies no calibration for the selected graph or across the 30 basins. [Detected lagged edges](results/detected_lagged_edges.csv) · [All 5,700 positive-lag statistics and p-values](results/all_cross_lag_statistics.csv)

## Scientific interpretation

The broadband result supports competitive **forward detection counts** against archived GG and shows substantial overlap with PCMCI+. It also bounds that claim. The methods use different decision rules, VLGC flagged substantially more reverse directions on broadband, and both VLGC and PCMCI+ frequently flagged reverse directions in the high band. The low band showed the widest disagreement. PCMCI+ carried a median of 34 precipitation and 35 streamflow self-lags past PC1 there and produced just one positive-lag cross-variable edge. Lag-zero adjacency was present in every basin and usually had conflicting orientation marks. These observations characterize the fitted graphs. They leave low-band mechanisms unresolved. [Fit coverage and PC1 counts](results/fit_coverage.csv) · [Paired detections](results/agreement.csv)

PCMCI+ localized the strongest absolute forward ParCorr to a median of one day among broadband and high-band detections. Only Sycamore Creek (09510200) had a forward positive-lag edge in both filtered fits. Its strongest edges were at one day in the high band and 11 days in the low band. The low-band edge had partial `r = −0.0866`, native `p = 6.01 × 10⁻¹¹` and Holm-adjusted `p = 5.41 × 10⁻⁹`. That single paired case gives little support for a general PCMCI+ component lag contrast. The archived VLGC fits give a different timing quantity, the selected alignment and its within-basin dispersion, with forward median characteristic lags of 0.00 and 2.06 days and a nonzero low-band alignment IQR in all 30 basins. The archived fixed-lag cross-correlation comparison also recovered longer low-band lags in all 30. [PCMCI+ component timing](results/forward_component_lag_ordering.csv) · [Archived CAMELS timing](../real_world_camels/final_execution/results/findings.md)

The archived off-diagonal VLGC analyses describe low precipitation → high streamflow in 19/30 basins and high precipitation → low streamflow in 8/30. These are exploratory patterns from retrospective component fits. Controlled cross-band recovery was 11/30, with 74 flags in 120 independent cells. The present PCMCI+ comparison estimates same-band relationships and provides no test of the off-diagonal patterns. [Archived component-pair validation](../gg_component_validation/report.md)

The 2024 water-balance study used seasonal series and included aridity and snow fraction alongside precipitation and streamflow. The 2025 EGU abstract describes applying PCMCI+ and subsequent causal effect estimation to CAMELS-US. The present daily bivariate analysis benchmarks detection with matched series and has a narrower scope than the hydrological networks considered in those studies. [2024 water-balance study](https://www.nature.com/articles/s43247-024-01891-w.pdf) · [2025 EGU abstract](https://meetingorganizer.copernicus.org/EGU25/EGU25-4845.html)

## Configuration and reproduction

The configuration and 90-job schedule were frozen at 22:52:58 Bangkok time, before the run began at 22:53:03. All 90 fits finished by 22:56:07 with zero failures or recorded warnings. Each consumed the exact archived daily fit interval, 1 October 1991 through 1 October 2007, with 5,845 input rows. The runner reused the staged representations and the frozen population-SD standardization. Broadband matched every archived GG input element-for-element. Tigramite 5.2.8.1 used analytic ParCorr, `pc_alpha = 0.01`, `tau_min = 0`, maximum lags of 45, 5 and 45 days and no directional constraints. Native CI-test lag padding gives 5,755 target days for broadband and low frequency and 5,835 for high frequency. Median fit times were 0.54 s, 0.38 s and 33.91 s, respectively. [Frozen configuration](configuration.json) · [Configuration ledger and fingerprints](configuration_ledger.json) · [Fit coverage](results/fit_coverage.csv) · [Execution log](execution.log)

The run used the existing cohort and archives. GG and VLGC decisions came from archived outputs. I verified the 90 native graph exports, all lag rows and Holm values independently, and regenerated the CSVs and tables byte-for-byte from the saved results. [Reproduction instructions](reproduction.md) · [Fit runner](run.py) · [Table and evidence exporter](summarize.py)
